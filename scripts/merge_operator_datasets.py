"""Build a separate AscendC task set with five JSONL cases per operator.

Original reference computation and model initialization are preserved. Case JSON
must be deployed alongside each reference, as with NPUKernelBench.
No model forward, CUDA or NPU execution is used by this builder.
"""
import argparse
import ast
import copy
import hashlib
import json
import os
import io
import tokenize
from collections import Counter
from pathlib import Path

os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
import torch

SOURCES = (
    ("npukernelbench", "/home/docker/datasets/ascendc-rl-datasets/NPUKernelBench", "operator_tasks.npukernelbench.jsonl", "op_tasks"),
    ("cannops", "/home/docker/datasets/ascendc-rl-datasets/CANN_Ops", "operator_tasks.cannops.jsonl", "src"),
    ("drkernel", "/home/docker/datasets/op_tasks/op_assets_drkernel_2k_difficulty_filtered_v3", "operator_tasks.ascendc.jsonl", "op_tasks"),
)


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def dumps(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def coverage(case):
    """Prefer distinct dtypes, attributes, ranks and sizes, not the first five rows."""
    features = set()
    for index, spec in enumerate(case.get("inputs", [])):
        for key in ("dtype", "type", "value", "shape", "shapes"):
            if key in spec:
                features.add((index, key, dumps(spec[key])))
    return features


def select_cases(cases):
    if not cases:
        raise ValueError("empty case list")
    if len(cases) <= 5:
        indices = list(range(len(cases)))
    else:
        indices, seen = [], set()
        while len(indices) < 5:
            index = max((i for i in range(len(cases)) if i not in indices),
                        key=lambda i: (len(coverage(cases[i]) - seen), -i))
            indices.append(index)
            seen |= coverage(cases[index])
    while len(indices) < 5:
        indices.append(indices[len(indices) % len(cases)])
    selected = []
    for number, index in enumerate(indices):
        case = copy.deepcopy(cases[index])
        case.update(case_id=number, seed=20260928 + number, source_case_index=index)
        selected.append(case)
    return selected


def input_namespace(source):
    """Only evaluate input helpers and constant assignments, on the meta device.

    Skip model classes, NPU imports and unused optional model dependencies.
    """
    tree = ast.parse(source)
    allowed = (ast.Assign, ast.AnnAssign, ast.FunctionDef)
    body = [n for n in tree.body if isinstance(n, allowed) or
            (isinstance(n, ast.ClassDef) and n.name != "Model")]
    import math
    import numpy as np
    ns = {"torch": torch, "nn": torch.nn, "F": torch.nn.functional, "math": math, "np": np}
    with torch.device("meta"):
        exec(compile(ast.Module(body=body, type_ignores=[]), "<input helpers>", "exec"), ns)
    return tree, ns


def describe(value, name):
    if isinstance(value, torch.Tensor):
        return dict(name=name, type="tensor", required=True,
                    dtype=str(value.dtype).removeprefix("torch."), shape=list(value.shape))
    if isinstance(value, torch.nn.Module):
        return dict(name=name, type="module", class_name=type(value).__name__,
                    construction="reference_get_init_inputs",
                    parameters=[describe(v, k) for k, v in value.named_parameters()])
    if isinstance(value, dict):
        return dict(name=name, type="mapping", items={k: describe(v, k) for k, v in value.items()})
    if isinstance(value, (tuple, list)):
        return dict(name=name, type="sequence", container=type(value).__name__,
                    items=[describe(v, str(i)) for i, v in enumerate(value)])
    if isinstance(value, torch.dtype):
        return dict(name=name, type="attr", dtype="torch.dtype", value=str(value))
    # Ensure values can be represented in JSON without lossy string conversion.
    json.dumps(value)
    return dict(name=name, type="attr", required=True, dtype=type(value).__name__, value=value)


def drkernel_cases(source):
    tree, ns = input_namespace(source)
    model = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Model")
    forward = next(n for n in model.body if isinstance(n, ast.FunctionDef) and n.name == "forward")
    names = [n.arg for n in forward.args.args[1:]]
    # Vary batch_size only when it is used exclusively by the input generator.
    # Never change model construction, flattened feature dimensions or derived globals.
    outside_inputs = [n for n in tree.body if not (
        isinstance(n, ast.FunctionDef) and n.name == "get_inputs")]
    referenced = {n.id for root in outside_inputs for n in ast.walk(root)
                  if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    batch = ns.get("batch_size")
    can_vary = isinstance(batch, int) and batch >= 5 and "batch_size" not in referenced
    batches = sorted({max(1, batch // 4), max(1, batch // 2), max(1, batch * 3 // 4), batch - 1, batch}) if can_vary else []
    if len(batches) != 5:
        batches = [batch] * 5
    cases = []
    for number in range(5):
        overrides = {"batch_size": batches[number]} if can_vary else {}
        ns.update(overrides)
        with torch.device("meta"):
            values = ns["get_inputs"]()
            try:
                init = ns["get_init_inputs"]()
            except NotImplementedError as exc:
                # Some initializers convert a small literal tensor to a list.
                # Extract its literal without allocating real input/model tensors.
                class LiteralToList(ast.NodeTransformer):
                    def visit_Call(self, node):
                        if (isinstance(node.func, ast.Attribute) and node.func.attr == "tolist"
                                and isinstance(node.func.value, ast.Call)
                                and ast.unparse(node.func.value.func) == "torch.tensor"):
                            value = ast.literal_eval(node.func.value.args[0])
                            return ast.copy_location(ast.parse(repr(value), mode="eval").body, node)
                        return self.generic_visit(node)
                init_node = copy.deepcopy(next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "get_init_inputs"))
                original_dump = ast.dump(init_node)
                converted = ast.fix_missing_locations(LiteralToList().visit(init_node))
                if ast.dump(converted) == original_dump:
                    raise exc
                exec(compile(ast.Module(body=[converted], type_ignores=[]), "<literal initializer>", "exec"), ns)
                init = ns["get_init_inputs"]()
        cases.append(dict(case_id=number, seed=20260928 + number,
                          generator="reference_get_inputs", globals=overrides,
                          inputs=[describe(v, names[i] if i < len(names) else f"arg{i}") for i, v in enumerate(values)],
                          init_inputs=[describe(v, str(i)) for i, v in enumerate(init)]))
    return cases


def wrap_source(source, op, cases, kind):
    """Keep the original Model/get_init_inputs, add a standalone JSON case adapter."""
    if kind == "drkernel":
        # Rename the old input helper and all its references (some initializers
        # call it for dimensions). Do not rewrite strings, model math or formatting.
        lines = source.splitlines(keepends=True)
        offsets = [0]
        for line in lines:
            offsets.append(offsets[-1] + len(line))
        tokens = list(tokenize.generate_tokens(io.StringIO(source).readline))
        for token in reversed(tokens):
            if token.type == tokenize.NAME and token.string == "get_inputs":
                start = offsets[token.start[0] - 1] + token.start[1]
                end = offsets[token.end[0] - 1] + token.end[1]
                source = source[:start] + "_make_case_inputs" + source[end:]
    common = f'''

# Five-case dataset adapter. The same-name JSON sidecar is required.
import builtins as _case_builtins
import io as _case_io
import json as _case_json
import os as _case_os

_CASE_FILE = {op + '.json'!r}

def _read_five_cases():
    path = _case_os.path.join(_case_os.path.dirname(__file__), _CASE_FILE)
    with _case_builtins.open(path, encoding="utf-8") as stream:
        text = stream.read()
    cases = [_case_json.loads(line) for line in text.splitlines() if line.strip()]
    if len(cases) != 5:
        raise ValueError(f"{{_CASE_FILE}} must contain exactly five cases")
    return cases
'''
    if kind == "drkernel":
        return source + common + '''
def _check_case_input(value, spec):
    if spec["type"] == "tensor":
        if list(value.shape) != spec["shape"] or str(value.dtype).removeprefix("torch.") != spec["dtype"]:
            raise ValueError("JSON input spec disagrees with reference generator: " + spec["name"])
    elif spec["type"] == "sequence":
        if len(value) != len(spec["items"]):
            raise ValueError("JSON sequence length disagrees with reference generator")
        for item, child in zip(value, spec["items"]):
            _check_case_input(item, child)

def get_input_groups():
    groups = []
    for case in _read_five_cases():
        overrides = case.get("globals", {})
        previous = {key: globals()[key] for key in overrides}
        try:
            globals().update(overrides)
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(case["seed"])
                inputs = _make_case_inputs()
                if len(inputs) != len(case["inputs"]):
                    raise ValueError("JSON input count disagrees with reference generator")
                for value, spec in zip(inputs, case["inputs"]):
                    _check_case_input(value, spec)
                groups.append(inputs)
        finally:
            globals().update(previous)
    return groups
'''
    return source + common + '''
_original_get_input_groups = get_input_groups
_active_case_json = None

def open(file, *args, **kwargs):
    # Module-local override only: do not patch builtins or another task's loader.
    if _active_case_json is not None and _case_os.path.basename(_case_os.fspath(file)) == _CASE_FILE:
        return _case_io.StringIO(_active_case_json)
    return _case_builtins.open(file, *args, **kwargs)

def get_input_groups():
    global _active_case_json
    groups = []
    try:
        for case in _read_five_cases():
            _active_case_json = _case_json.dumps(case) + "\\n"
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(case["seed"])
                one = _original_get_input_groups()
            if len(one) != 1:
                raise ValueError("reference must return one input group per JSON case")
            groups.extend(one)
    finally:
        _active_case_json = None
    return groups
'''


def build(output):
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    base = Path(SOURCES[0][1]) / SOURCES[0][2]
    template_row = read_rows(base)[0]
    template_op = template_row["metadata"]["op_name"]
    template = dumps(template_row["prompt"])
    output.mkdir(parents=True)
    assets = output / "op_tasks"
    assets.mkdir()
    rows, manifest, failures = [], [], []
    seen = set()
    for kind, root, listing, folder in SOURCES:
        root = Path(root)
        for row in read_rows(root / listing):
            op = row["metadata"]["op_name"]
            if op in seen or Path(op).name != op:
                raise ValueError(f"duplicate/invalid op_name: {op}")
            seen.add(op)
            path = root / folder / f"{op}.py"
            source = path.read_text()
            try:
                cases = drkernel_cases(source) if kind == "drkernel" else select_cases(read_rows(path.with_suffix(".json")))
                modified = wrap_source(source, op, cases, kind)
                ast.parse(modified)
            except Exception as exc:
                failures.append(dict(op_name=op, error=f"{type(exc).__name__}: {exc}"))
                continue
            (assets / f"{op}.py").write_text(modified)
            (assets / f"{op}.json").write_text("".join(dumps(c) + "\n" for c in cases))
            entry = copy.deepcopy(row)
            entry["prompt"] = json.loads(template.replace(template_op, op))
            entry["label"] = op
            entry["metadata"].update(case_count=5, task_source_sha256=sha(modified),
                                     merged_dataset_source=kind)
            rows.append(entry)
            shape_variants = len({dumps(c["inputs"]) for c in cases})
            manifest.append(dict(op_name=op, source=str(path), source_sha256=sha(source),
                                 output_sha256=sha(modified), dataset=kind,
                                 distinct_input_specs=shape_variants,
                                 source_case_indices=[c.get("source_case_index") for c in cases]))
        print(kind, dict(Counter(r["metadata"]["merged_dataset_source"] for r in rows)), flush=True)
    (output / "operator_tasks.jsonl").write_text("".join(dumps(r) + "\n" for r in rows))
    (output / "manifest.jsonl").write_text("".join(dumps(r) + "\n" for r in manifest))
    report = dict(tasks=len(rows), cases=len(rows)*5, sources=dict(Counter(r["dataset"] for r in manifest)),
                  input_spec_counts=dict(Counter(r["distinct_input_specs"] for r in manifest)),
                  prompt_template=str(base), failures=failures,
                  validation="AST and meta-device input generation only; no model forward or NPU validation")
    (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if failures:
        raise RuntimeError("Some tasks failed conversion; do not use this incomplete output")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    build(parser.parse_args().output)
