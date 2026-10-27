"""Real Megatron torch_dist model/Adam roundtrip on CPU (DP2 save -> DP1 load)."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

NUM_GPUS = 0
ROOT = Path(__file__).resolve().parents[1]


def test_megatron_checkpoint_roundtrip(tmp_path):
    megatron = Path(os.environ.get("MEGATRON_PATH", "/workspace/Megatron-LM"))
    if not (megatron / "megatron/core/dist_checkpointing").is_dir():
        pytest.skip("Set MEGATRON_PATH to run the native Megatron checkpoint test")
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONPATH=os.pathsep.join([str(ROOT), str(megatron), os.environ.get("PYTHONPATH", "")]),
    )
    for command in (
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=2",
            str(Path(__file__).resolve()),
            "--worker",
            "save",
            str(tmp_path),
        ],
        [sys.executable, str(Path(__file__).resolve()), "--worker", "load", str(tmp_path)],
    ):
        result = subprocess.run(command, env=env, cwd=ROOT, capture_output=True, text=True, timeout=120)
        assert result.returncode == 0, result.stdout + result.stderr


def worker(mode, folder):
    import copy
    from types import SimpleNamespace

    import torch
    import torch.distributed as dist
    from megatron.core import dist_checkpointing
    from megatron.core.dist_checkpointing.optimizer import (
        get_param_id_to_sharded_param_map,
        optim_state_to_sharding_state,
    )
    from megatron.core.transformer.module import MegatronModule
    from torch import nn

    from vime.backends.megatron_utils.dspark.checkpoint import validate_draft_metadata
    from vime.backends.megatron_utils.dspark.common import DSparkConfig
    from vime.backends.megatron_utils.dspark.modeling import DSparkModel

    folder = Path(folder)
    if mode == "save":
        dist.init_process_group("gloo")
    else:
        dist.init_process_group("gloo", init_method=f"file://{folder}/load_rendezvous", rank=0, world_size=1)
    # The native writer uses CUDA sync/device selection even for CPU tensors.
    # Adapt those device-only hooks; serialization and Gloo collectives remain real.
    torch.cuda.synchronize = lambda: None
    torch.cuda.current_device = lambda: torch.device("cpu")
    rank = dist.get_rank()
    tp_groups = [dist.new_group([r]) for r in range(dist.get_world_size())]
    torch.manual_seed(71)
    model = MegatronModule(SimpleNamespace())
    model.tp_group = tp_groups[rank]
    model.embedding = nn.Embedding(8, 4)
    model.draft_model = DSparkModel(
        DSparkConfig(
            block_size=2,
            num_draft_layers=1,
            target_layer_ids=(0,),
            mask_token_id=6,
            num_anchors=2,
            markov_rank=2,
            hidden_size=4,
            vocab_size=8,
            org_vocab_size=8,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=2,
            intermediate_size=8,
        )
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    def step():
        optimizer.zero_grad()
        sum(p.square().mean() for p in model.parameters()).backward()
        optimizer.step()

    def sharded_state():
        model_sd = model.sharded_state_dict(metadata={"dp_cp_group": dist.group.WORLD})
        optim_sd = copy.deepcopy(optimizer.state_dict())
        steps = {i: state["step"] for i, state in optim_sd["state"].items()}
        mapping = get_param_id_to_sharded_param_map(model_sd, model.parameters())
        assert len(mapping) == len(list(model.parameters()))
        optim_state_to_sharding_state(optim_sd, mapping, exclude_keys=("step",))
        return {"model": model_sd, "optimizer": optim_sd, "steps": steps, "iteration": 3}

    checkpoint = folder / "checkpoint"
    if mode == "save":
        step()
        checkpoint.mkdir(exist_ok=True)
        dist.barrier()
        dist_checkpointing.save(sharded_state(), str(checkpoint))
        before = {n: p.detach().clone() for n, p in model.named_parameters()}
        step()
        if rank == 0:
            torch.save(
                {"before": before, "after": model.state_dict(), "optimizer": optimizer.state_dict()},
                folder / "expected.pt",
            )
    else:
        # Allocate optimizer tensors as required by Megatron's loading template.
        step()
        metadata = dist_checkpointing.load_tensors_metadata(str(checkpoint))
        validate_draft_metadata(model.draft_model, metadata)
        with torch.no_grad():
            for p in model.parameters():
                p.fill_(99)
        identities = [id(p) for p in model.parameters()]
        loaded = dist_checkpointing.load(sharded_state(), str(checkpoint))
        model.load_state_dict(loaded["model"], strict=True)
        for key, value in loaded["steps"].items():
            loaded["optimizer"]["state"][key]["step"] = value
        optimizer.load_state_dict(loaded["optimizer"])
        assert loaded["iteration"] == 3
        assert [id(p) for p in model.parameters()] == identities
        expected = torch.load(folder / "expected.pt", weights_only=True)
        for name, param in model.named_parameters():
            torch.testing.assert_close(param, expected["before"][name], rtol=0, atol=0)
        step()
        for name, param in model.named_parameters():
            torch.testing.assert_close(param, expected["after"][name], rtol=0, atol=0)
        for key, state in optimizer.state_dict()["state"].items():
            for name, value in state.items():
                torch.testing.assert_close(value, expected["optimizer"]["state"][key][name], rtol=0, atol=0)
    dist.barrier()
    dist.destroy_process_group()


if __name__ == "__main__":
    assert sys.argv[1] == "--worker"
    worker(sys.argv[2], sys.argv[3])
