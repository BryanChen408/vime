"""Fail closed if a CPU acceptance check attempts accelerator or Ray startup."""

import os
from contextlib import ExitStack, contextmanager
from unittest.mock import patch


@contextmanager
def no_accelerators():
    with ExitStack() as stack:
        stack.enter_context(patch.dict(os.environ, ASCEND_RT_VISIBLE_DEVICES="", CUDA_VISIBLE_DEVICES=""))
        import torch
        import torch_npu  # noqa: F401

        def forbidden(*args, **kwargs):
            raise RuntimeError("CPU-only check forbids accelerator initialization and Ray connections")

        if torch.npu.is_initialized() or torch.cuda.is_initialized():
            raise RuntimeError("Run CPU-only checks in a fresh process without accelerator state")
        for owner, name in ((torch.npu, "_lazy_init"), (torch.cuda, "_lazy_init"), (torch_npu._C, "_npu_init")):
            stack.enter_context(patch.object(owner, name, forbidden))
        import ray

        stack.enter_context(patch.object(ray, "init", forbidden))
        yield
        if torch.npu.is_initialized() or torch.cuda.is_initialized():
            raise RuntimeError("CPU-only check unexpectedly initialized an accelerator")


if __name__ == "__main__":
    import sys

    import pytest

    with no_accelerators():
        result = pytest.main(sys.argv[1:])
    sys.exit(result)
