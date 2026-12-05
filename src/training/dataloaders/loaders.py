from torch.utils.data import DataLoader, Subset


def create_data_loaders(dataset, cfg):
    """Split an ordered dataset and create its training, validation, and test loaders."""
    n_total = len(dataset)
    n_test = int(n_total * cfg["test_split"])
    n_val = int(n_total * cfg["val_split"])
    n_train = n_total - n_val - n_test

    # Keep time-ordered blocks separate to avoid leakage from adjacent frames.
    train_ds = Subset(dataset, range(0, n_train))
    val_ds = Subset(dataset, range(n_train, n_train + n_val))
    test_ds = Subset(dataset, range(n_train + n_val, n_total))

    device = cfg["device"]
    loader_kwargs = {
        "batch_size": cfg["batch_size"],
        "num_workers": cfg["num_workers"],
        "pin_memory": device == "cuda",
        "persistent_workers": cfg["num_workers"] > 0,
    }
    if cfg["num_workers"] > 0:
        loader_kwargs["prefetch_factor"] = 2

    train_loader = DataLoader(train_ds, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_ds, shuffle=False, **loader_kwargs)
    test_indices = range(n_train + n_val, n_total)

    return train_loader, val_loader, test_loader, train_ds, test_indices
