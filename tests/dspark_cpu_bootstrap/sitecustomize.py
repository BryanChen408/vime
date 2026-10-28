"""Opt-in CPU test harness inherited by Gloo/checkpoint child processes.

Only use via PYTHONPATH=tests/dspark_cpu_bootstrap. NPU presence is simulated
for orchestration tests, but all real accelerator initialization is forbidden.
Restore PyTorch's CPU optimizer dispatch and checkpoint device default after
loading torch_npu: its global patches otherwise query hardware for CPU tensors.
Real inference dependency checks run separately without these CPU adaptations.
"""

import os

os.environ["TORCH_DEVICE_BACKEND_AUTOLOAD"] = "0"
os.environ["ASCEND_RT_VISIBLE_DEVICES"] = ""
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import torch
import torch.optim.optimizer as optimizer
from torch.utils.checkpoint import DefaultDeviceType

cpu_foreach_devices = optimizer._get_foreach_kernels_supported_devices
import torch_npu


def forbidden(*args, **kwargs):
    raise RuntimeError("DSpark CPU regression forbids accelerator/Ray initialization")


torch.cuda._lazy_init = forbidden
torch.npu._lazy_init = forbidden
torch_npu._C._npu_init = forbidden
# This is a simulated hardware-presence flag, not evidence of available cards.
torch.npu.is_available = lambda: True
optimizer._get_foreach_kernels_supported_devices = cpu_foreach_devices
DefaultDeviceType.set_device_type("cpu")

import ray

ray.init = forbidden
