# Scenario comparison (test set)

* **Scenario 1: 3 static SUs**: three static SUs; 50,196 test samples; trained on this data.
* **Scenario 2: trained**: moving SU (one SU at three positions); 52,406 test samples; trained on this data.

## Overall test metrics (confidence threshold 0.5; AUC threshold-free)

| Model | Scenario 1: 3 static SUs F1 | PD | PFA | AUC | MCC | Scenario 2: trained F1 | PD | PFA | AUC | MCC |
|---|---|---|---|---|---|---|---|---|---|---|
| CEL-CNN | 0.9594 | 0.9438 | 0.0092 | 0.9819 | 0.9442 | 0.9005 | 0.8511 | 0.0152 | 0.9508 | 0.8676 |
| SpectralGNN | 0.9664 | 0.9552 | 0.0084 | 0.9811 | 0.9537 | 0.9073 | 0.8783 | 0.0225 | 0.9603 | 0.8738 |
| SpectralConcatMLP | 0.9667 | 0.9570 | 0.0089 | 0.9790 | 0.9541 | 0.9101 | 0.8809 | 0.0214 | 0.9615 | 0.8776 |
