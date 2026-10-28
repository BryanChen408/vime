"""Apply pinned source patches locally and record the inherited binary ABI."""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

ASSETS = Path(__file__).resolve().with_name("runtime")


def git(repo, *args, check=True):
    return subprocess.run(["git", "-C", str(repo), *args], check=check, capture_output=True, text=True)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(args):
    manifest = json.loads((ASSETS / "manifest.json").read_text())
    root = args.root.resolve()
    record = {"manifest": manifest, "python": sys.version, "repositories": {}, "binary_files": {}}
    for name, base, source in (
        ("vllm", manifest["vllm_base"], args.vllm_source),
        ("vllm-ascend", manifest["ascend_base"], args.ascend_source),
    ):
        repo = root / name
        if git(source, "rev-parse", "HEAD").stdout.strip() != base:
            raise ValueError(f"{source}: source HEAD must match pinned ABI baseline {base}")
        git(repo, "merge-base", "--is-ancestor", base, "HEAD")
        patch = ASSETS / f"{name}.patch"
        already_applied = git(repo, "apply", "--reverse", "--check", str(patch), check=False).returncode == 0
        if not already_applied:
            if git(repo, "status", "--porcelain", "--untracked-files=no").stdout.strip():
                raise ValueError(f"{repo}: preserve existing changes; cannot apply patch")
            git(repo, "apply", "--check", str(patch))
            git(repo, "apply", str(patch))
        # Verify every delivered source file, even when a patch was applied earlier.
        hashes = json.loads((ASSETS / f"{name}.sha256.json").read_text())
        for relative, expected in hashes.items():
            if digest(repo / relative) != expected:
                raise ValueError(f"{repo / relative}: differs from delivered DSpark patch")
        record["repositories"][name] = {
            "path": str(repo),
            "base": base,
            "head": git(repo, "rev-parse", "HEAD").stdout.strip(),
            "patch_sha256": digest(patch),
            "source_sha256": hashes,
        }
    # Python-only overlays inherit exact installed compiled libraries and metadata.
    # Copy rather than rebuild CANN kernels or upgrade shared PyTorch.
    files = [(args.vllm_source / "vllm/_version.py", root / "vllm/vllm/_version.py")]
    files.extend(
        (p, root / "vllm-ascend/vllm_ascend" / p.name) for p in (args.ascend_source / "vllm_ascend").glob("*.so")
    )
    if len(files) < 3:
        raise ValueError("Ascend compiled extensions missing from the pinned source installation")
    for source, destination in files:
        shutil.copy2(source, destination)
        record["binary_files"][str(destination)] = {"source": str(source), "sha256": digest(destination)}
    site = Path(sysconfig.get_path("purelib"))
    if root not in site.parents:
        raise ValueError("Use the isolated vllm/.venv/bin/python")
    # Explicit precedence over editable installs in inherited system site-packages.
    paths = [str(root / "vllm"), str(root / "vllm-ascend")]
    (site / "00_dspark_sources.pth").write_text(f"import sys; sys.path[:0] = {paths!r}\n")
    (root / "runtime.json").write_text(json.dumps(record, indent=2, ensure_ascii=False) + "\n")
    print(f"Prepared isolated DSpark sources: {root}")
    print("No accelerator/Ray startup. Shared sources and Python packages unchanged.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--vllm-source", type=Path, required=True)
    parser.add_argument("--ascend-source", type=Path, required=True)
    prepare(parser.parse_args())
