import numpy as np
import torch


SU_LOCATIONS = {
    # Keep order and coordinates aligned with python-sim su-001 through su-003.
    "su1": np.array([2.5, 1.443375673]),
    "su2": np.array([2.5, 0.6]),
    "su3": np.array([3.4, 2.4]),
}

CFG = {
    "input_dim": 32,  # 10 psd + 10 snr + 10 binary + 2 loc
    "latent_dim": 64,
    "n_su": 3,
    "n_ch": 10,
    "n_rounds": 2,  # GNN message passing rounds
    "batch_size": 128,
    "lr": 1e-3,
    "weight_decay": 1e-4,
    "n_epochs": 50,
    "val_split": 0.15,
    "test_split": 0.15,
    "device": "cuda" if torch.cuda.is_available() else "cpu",
    "save_dir": "./checkpoints",
    "log_every": 5,  # print metrics every N epochs
    "num_workers": 2,
    "progress_every_batches": 100,
}
