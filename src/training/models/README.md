# The three compared models

This note explains the three models used in the seed-42 comparison
([results/scenario1/comparison_seed42/](../results/scenario1/comparison_seed42/)):

| Model | What it is | Parameters |
|---|---|---|
| **CEL-CNN** | The paper's model. Each SU has its own CNN; the SUs average their weights after every epoch and average their probabilities at test time. | 47,790 |
| **SpectralGNN** | Our model. One shared CNN encoder per SU, then a small graph-attention step that learns how much to trust each SU on each channel. | 22,404 |
| **SpectralConcatMLP** | Our simple baseline. Puts every SU's spectrum side by side and lets one small MLP decide each channel. | 20,747 |

All three solve the same task. They read the same input and are scored the
same way.

---

## 1. The shared task and input

**Task.** There are 3 secondary users (SUs) and 10 channels. In each time
step every SU records a short IQ capture. For each of the 10 channels the
model must say whether a primary user (PU) is transmitting there. This is
multi-label classification: 10 independent yes/no outputs. The labels come
from the PU event logs.

**Input: a PSD grid per SU.** Each SU's IQ capture is turned into a power
spectrum with Welch's method. The spectrum is cut into 10 channels of 64
bins, and adjacent bins are averaged down to 32. So each SU contributes a
`32 × 10` image: frequency bins inside a channel × channel.
(`training/common/data.py`)

```python
_, psd = signal.welch(iq_complex, fs=sample_rate_hz,
                      nperseg=640, noverlap=320, nfft=640,
                      return_onesided=False)
psd_db = 10 * np.log10(np.fft.fftshift(np.abs(psd)) + 1e-12).reshape(10, 64)

# 64 bins per channel -> 32 bins per channel, transposed to (32, 10)
grid = psd_db.reshape(10, 32, 2).mean(axis=2).T
```

A training sample is therefore a tensor of shape `(3 SUs, 32 bins, 10 channels)`
and a label vector of 10 zeros and ones.

**Common training protocol.**
- Chronological split: 234,254 train / 50,196 validation / 50,196 test frames.
- Loss: BCE with logits, using `pos_weight = negatives / positives` per channel.
- 30 epochs, batch size 128, seed 42.
- The checkpoint kept is the epoch with the best **validation F1** at a 0.5 threshold.

---

## 2. CEL-CNN (the paper's model)

### Idea in plain words

Each SU trains **its own CNN** on its own spectrum to predict all 10 channels.
After every epoch the three CNNs **average their weights** (CEL means
collaborative ensemble learning). This works like a small round of federated
learning. At test time each SU's CNN gives 10 probabilities, and the final
answer is the **average of the three SUs' probabilities**.

There is no learned fusion. Every SU always gets one-third of the vote, even
an SU that is too far away to hear the PU.

### The per-SU CNN (`models/cel_cnn.py`)

The network has a shared stem, then **grouped convolutions** that give each
channel its own small branch, then one linear head per channel:

```python
class DecoupledCNN(nn.Module):
    def __init__(self, n_ch=10, filters_per_channel=8):
        super().__init__()
        g = n_ch * filters_per_channel                       # 80
        self.shared_conv = nn.Conv2d(1, 40, 3, padding=1)    # sees all channels
        self.conv2 = nn.Conv2d(40, g, 3, padding=1, groups=n_ch)  # per-channel branches
        self.conv3 = nn.Conv2d(g,  g, 3, padding=1, groups=n_ch)
        self.conv4 = nn.Conv2d(g,  g, 3, padding=1, groups=n_ch)
        self.max_pool = nn.MaxPool2d((4, 1))
        self.avg_pool = nn.AvgPool2d((4, 5))
        self.heads = nn.ModuleList(nn.Linear(32, 1) for _ in range(n_ch))
    # forward: (B, 1, 32, 10) -> conv/BN/ReLU stack -> one logit per channel -> (B, 10)
```

`groups=n_ch` splits the 80 filters into 10 groups of 8. Group *c* only
feeds channel *c*'s head, so each channel gets its own specialised feature
extractor.

### Training loop (`common/training.py`)

```python
models = [DecoupledCNN() for _ in range(3)]            # one per SU
for epoch in range(n_epochs):
    for spectra, targets in train_loader:              # spectra: (B, 3, 32, 10)
        for su, (model, opt) in enumerate(zip(models, optimizers)):
            loss = criterion(model(spectra[:, su:su+1]), targets)   # SU sees only its own PSD
            loss.backward(); opt.step()
    aggregate_cel_models(models)     # average weights across SUs (branch by branch)
```

Inference uses soft fusion:

```python
logits = torch.stack([m(spectra[:, su:su+1]) for su, m in enumerate(models)], dim=1)
probs  = torch.sigmoid(logits).mean(dim=1)             # (B, 10)
```

SGD with momentum is used (lr 0.05, divided by 5 every 20 epochs).

**About its loss curves:** the CEL-CNN loss in `training_convergence.png` is
the average of the three per-SU losses, each measured before fusion. That is
why it sits higher than the other two models' loss, which is measured on the
fused output. Compare models on validation F1, not on loss.

---

## 3. SpectralGNN (our model)

### Idea in plain words

SpectralGNN keeps the best part of CEL-CNN, a CNN that reads each SU's
spectrum, and replaces the fixed average with **learned fusion**:

1. **Encode.** One shared CNN turns each SU's `32 × 10` grid into 10
   *tokens*, one 32-number summary per channel.
2. **Talk.** For each channel, the 3 SU tokens run one round of **attention**
   over a graph of the SUs. A distance prior makes nearby SUs count a bit
   more by default.
3. **Weigh.** A *reliability* score per SU per channel is turned into
   softmax weights. An SU that clearly sees a PU can outvote SUs that see
   nothing, which a plain average cannot do.
4. **Decide.** A small convolution mixes neighbouring channels to handle
   leakage across band edges. A linear head then outputs one logit per
   channel.

### Step 0: noise-floor referencing

Before the CNN, each SU frame is shifted so that its median bin is 0 dB, then
scaled by 1/10. This removes gain drift between receivers while keeping the
height of a PU tone above the noise floor.

```python
def reference_to_noise_floor(psd_grid):           # (..., 32, 10) in dB
    floor = psd_grid.flatten(start_dim=-2).median(dim=-1).values
    return (psd_grid - floor[..., None, None]) / 10.0
```

### Step 1: per-SU token encoder (`models/spectral_gnn.py`)

```python
class SpectralTokenEncoder(nn.Module):
    # Conv(5x3) -> Conv(3x3) -> MaxPool over bins -> Conv(3x1)
    # then [max over bins, mean over bins] -> Linear -> + channel embedding
    def forward(self, psd_grid):                       # (B, 32, 10)
        f = self.features(psd_grid.unsqueeze(1))       # (B, 32 filters, 8, 10)
        pooled = torch.cat([f.max(dim=2).values, f.mean(dim=2)], dim=1)
        tokens = self.project(pooled.transpose(1, 2))  # (B, 10, 32)
        return F.relu(tokens + self.channel_embedding)
```

The kernels span 3 neighbouring channels, so a token can see leakage from
adjacent bands. Max-pooling over bins resembles the hardware's
"strongest bin" tone detector.

Each token also feeds a **local head**, a per-SU occupancy guess. During
training the local heads get an **auxiliary loss** (weight 0.3), so each SU's
token stays meaningful on its own.

### Steps 2–4: fusion (`SpectralGNN.fuse`)

```python
tokens = tokens + self.location_embedding(self.normalised_locations)  # where is each SU
tokens = self.su_attention(tokens, self.log_edge_weights, su_mask)    # SUs exchange info

reliability = self.reliability(tokens).squeeze(-1)                    # (B, 10, 3)
reliability = reliability.masked_fill(~su_mask[:, None, :], -inf)     # drop missing SUs
weights = torch.softmax(reliability, dim=-1)                          # trust per SU, per channel
fused = (weights.unsqueeze(-1) * tokens).sum(dim=2)                   # (B, 10, 32)

fused = fused + F.relu(self.channel_mixer(fused.transpose(1, 2))).transpose(1, 2)
logits = self.global_head(fused).squeeze(-1)                          # (B, 10)
```

The attention layer is ordinary scaled dot-product attention among the 3 SUs
of a channel, plus a learned bias toward close neighbours:

```python
scores = (Q @ K.transpose(-1, -2)) / sqrt(d)
scores = scores + self.distance_scale * log_edge_weights   # inverse-distance graph prior
scores = scores.masked_fill(~su_mask[:, None, None, :], -inf)
messages = softmax(scores) @ V
```

**Missing SUs.** `su_mask` removes an SU from both the attention and the
reliability softmax. The same trained weights therefore still work when an
SU goes offline.

### Training

The training uses AdamW with cosine learning-rate decay and gradient
clipping. The loss is the main BCE plus 0.3 × the auxiliary per-SU loss
(`common/training.py`). The training run also drops one random SU from 15% of
samples. The `SpectralGNN-NoSUDropout` ablation showed this adds little:
test F1 0.9664 with dropout vs 0.9656 without. It is not part of this
comparison.

---

## 4. SpectralConcatMLP (our simple baseline)

### Idea in plain words

This is the "no clever fusion" baseline. To decide channel *c*, it takes the
PSD bins of channels *c−1, c, c+1* from **all 3 SUs**, concatenates them into
one long vector, and passes that vector through a small MLP. The **same MLP
is shared by all 10 channels**, plus a learned bias per channel. The fusion
centre sees all the raw evidence but has no notion of which SU to trust.

```python
class SpectralConcatMLP(nn.Module):
    def __init__(self, n_su=3, n_ch=10, bins=32, hidden_dim=64, context=1):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(n_su * bins * 3, 64), nn.LayerNorm(64), nn.ReLU(), nn.Dropout(0.1),
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1),
        )
        self.channel_bias = nn.Parameter(torch.zeros(n_ch))

    def forward(self, spectra, su_mask=None):                 # (B, 3, 32, 10)
        x = reference_to_noise_floor(spectra)
        if su_mask is not None:                               # missing SU -> zeros
            x = x * su_mask[:, :, None, None]
        x = F.pad(x, (1, 1))                                  # pad the channel axis
        windows = x.unfold(dimension=3, size=3, step=1)       # (B, 3, 32, 10, 3)
        windows = windows.permute(0, 3, 1, 2, 4).reshape(B, 10, -1)  # (B, 10, 288)
        return self.classifier(windows).squeeze(-1) + self.channel_bias
```

It has no convolutions and no attention. On a CPU it is by far the fastest
of the three (see below).

**Weak spot.** A missing SU becomes "all zeros", which the MLP never learned
to read as "unknown". Its accuracy drops sharply when it has only SU2:
F1 0.337, compared with 0.887 for SpectralGNN and 0.866 for CEL-CNN.

---

## 5. How they compare (seed 42, test split)

| | CEL-CNN | SpectralGNN | SpectralConcatMLP |
|---|---|---|---|
| F1 | 0.9594 | 0.9664 | **0.9667** |
| Mean PD | 0.9425 | 0.9542 | **0.9562** |
| Mean PFA | 0.93 % | **0.85 %** | 0.90 % |
| ROC AUC | **0.9819** | 0.9811 | 0.9790 |
| PD at PFA = 1 % | 0.948 | 0.956 | **0.958** |
| F1, SU1 missing | 0.947 | **0.962** | 0.961 |
| F1, only SU2 | 0.866 | **0.887** | 0.337 |
| Parameters | 47,790 | 22,404 | **20,747** |
| Laptop CPU latency, batch 512 (TorchScript), per sample | 1.38 ms | 0.56 ms | **0.014 ms** |

Bold marks the best value in each row. The latency row comes from
`benchmark_results/Intel-R-Core-TM-i5-1035G1-CPU-1-00GHz-cpu/`.

How to read this:

- Both spectral models beat CEL-CNN on F1 at the 0.5 threshold. The paired
  bootstrap gives a 95 % CI for the F1 gain of about +0.004 to +0.011 in both
  cases (`extended_metrics.json`).
- CEL-CNN has the highest overall AUC. Its advantage is at higher false-alarm
  rates; at PFA = 1 %, where a radio would actually operate, it is behind.
- With all SUs present, SpectralGNN and SpectralConcatMLP are about equal.
  The SU-failure rows show where learned fusion pays off: SpectralGNN holds
  up best when an SU is lost or only a weak SU remains.

The figures are in [results/scenario1/comparison_seed42/](../results/scenario1/comparison_seed42/). To regenerate
them, run `PYTHONPATH=src python -m training.scenario1.plot_comparison`.
