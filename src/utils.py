"""Small helpers used across the project: device choice, seeding, moving batches."""
import os
import random

import numpy as np
import torch


def get_device():
    """Pick the fastest available device: CUDA, then Intel GPU (xpu), then Apple (mps), else CPU.

    Set the environment variable MEDVQA_DEVICE (e.g. MEDVQA_DEVICE=cpu) to force a device.
    """
    if os.environ.get("MEDVQA_DEVICE"):
        return torch.device(os.environ["MEDVQA_DEVICE"])
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed):
    """Seed Python, NumPy and PyTorch so a run can be repeated exactly."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def to_device(batch, device):
    """Move every tensor in a batch dict to `device`; leave other values as they are."""
    return {key: value.to(device) if torch.is_tensor(value) else value
            for key, value in batch.items()}
