"""Hardware-independent model complexity: parameters, MACs, and size.

MACs (multiply-accumulates) per forward pass are counted with
torch.utils.flop_counter when available (PyTorch >= 2.1), which also sees
matrix products inside attention. Older PyTorch builds (e.g. on a Jetson
Nano) fall back to forward hooks on Conv, Linear, and GRUCell modules; that
fallback ignores bare matmuls, so prefer complexity numbers from a desktop
run.
"""

import io

import torch
import torch.nn as nn


def parameter_count(module):
    return sum(parameter.numel() for parameter in module.parameters())


def serialized_size_bytes(module):
    buffer = io.BytesIO()
    torch.save(module.state_dict(), buffer)
    return buffer.tell()


def _hook_macs(module, inputs):
    total = [0]

    def conv_hook(layer, _, output):
        kernel = layer.weight[0].numel()  # in_channels / groups * kernel size
        total[0] += output.numel() * kernel

    def linear_hook(layer, _, output):
        total[0] += output.numel() * layer.in_features

    def gru_hook(layer, layer_inputs, _):
        batch = layer_inputs[0].shape[0]
        total[0] += batch * 3 * layer.hidden_size * (layer.input_size + layer.hidden_size)

    handles = []
    for layer in module.modules():
        if isinstance(layer, (nn.Conv1d, nn.Conv2d)):
            handles.append(layer.register_forward_hook(conv_hook))
        elif isinstance(layer, nn.Linear):
            handles.append(layer.register_forward_hook(linear_hook))
        elif isinstance(layer, nn.GRUCell):
            handles.append(layer.register_forward_hook(gru_hook))
    try:
        with torch.no_grad():
            module(*inputs)
    finally:
        for handle in handles:
            handle.remove()
    return total[0], "module hooks (Conv/Linear/GRUCell only)"


def count_macs(module, inputs):
    """Return (MACs for one forward pass on ``inputs``, counting method)."""
    try:
        from torch.utils.flop_counter import FlopCounterMode
    except ImportError:
        return _hook_macs(module, inputs)
    counter = FlopCounterMode(display=False)
    with torch.no_grad(), counter:
        module(*inputs)
    return counter.get_total_flops() // 2, "torch.utils.flop_counter"


def describe_complexity(module, example_inputs, batch_size):
    """Complexity summary normalised to one sensing decision (one sample)."""
    macs, method = count_macs(module, example_inputs)
    return {
        "parameters": parameter_count(module),
        "serialized_size_kb": serialized_size_bytes(module) / 1024,
        "macs_per_sample": macs / batch_size,
        "mac_counting_method": method,
    }
