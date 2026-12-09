# Hardware experiment

Runs the real experiment with PlutoSDRs. Primary users (PUs) transmit tones
on randomly chosen channels, secondary users (SUs) capture IQ frames and
detect occupied channels, and a fusion server collects everything.

The band is 10 MHz wide and split into ten 1 MHz channels. Each PU event
occupies 0, 1 or 2 channels for 10–60 seconds. Each SU frame has 1024 IQ
samples.

## Files

```
experiment/
├── primary-user.py     # PU transmitter: picks channels, transmits tones, logs events
├── secondary-user.py   # SU receiver: captures IQ, runs energy detection, logs frames
├── fusion_server.py    # HTTP server that stores data sent by PUs and SUs
├── fusion_client.py    # background clients the PU/SU scripts use to send data
├── dataset_writer.py   # JSONL/JSON/CSV writers for frames and events
├── channel_creator.py  # builds the channel plan from config.yaml
├── config.py           # dataclasses for spectrum and channel settings
└── utils.py            # SDR setup and power-spectrum helpers
```

All settings are in [`src/config.yaml`](../config.yaml): one entry per
PlutoSDR (keyed by its URI) under `Primary_User` / `Secondary_User`, plus
`ChannelPlan`, `FusionServer`, `PrimaryDataset` and `SecondaryDataset`.

## Run

1. Install dependencies on every device (Jetson Nano: use `install.sh`):

   ```bash
   pip install -r requirements.txt
   ```

2. Edit `src/config.yaml`: add each Pluto URI, set `FusionServer.host` to
   the fusion machine's IP, and check the channel plan.

3. Start the fusion server:

   ```bash
   PYTHONPATH=src python src/experiment/fusion_server.py
   ```

4. Start each SU on its device:

   ```bash
   PYTHONPATH=src python src/experiment/secondary-user.py ip:192.168.2.1
   ```

5. Start each PU on its device:

   ```bash
   PYTHONPATH=src python src/experiment/primary-user.py ip:192.168.2.1
   ```

   The URI can also be given with the `PLUTO_URI` environment variable.

## Output

- `data/primary/<pu-id>.jsonl`: one PU occupation event per line.
- `data/secondary/<su-id>.jsonl`: one SU frame per line (timestamp, IQ,
  detected channels, SNR).
- `data/fusion/`: copies received by the fusion server.

Local files are flushed after every write, so stopping a script or the
server does not lose recorded data.
