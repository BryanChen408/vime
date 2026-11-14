import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import unittest


class TestDSparkCaptureArgs(unittest.TestCase):
    base_args = ["--vllm-compilation-config", '{"cudagraph_mode": "FULL_DECODE_ONLY"}']

    def capture_args(self, **overrides):
        script = Path(__file__).resolve().parents[1] / "scripts/run-qwen36-35b-polar-multi-pd.sh"
        source = script.read_text()
        start = source.index("# DSpark capture overrides")
        end = source.index("\n# ─── rollout", start)
        # Exercise the real argument block without running the launcher's Ray cleanup.
        block = source[start:end]
        self.assertIn('"${VLLM_ARGS[@]}"', source)
        dump = shlex.join([sys.executable, "-c", "import json,sys;print(json.dumps(sys.argv[1:]))"])
        shell = "set -eu\nVLLM_ARGS=(" + shlex.join(self.base_args) + ")\n" + block + "\n" + dump + ' "${VLLM_ARGS[@]}"'
        env = os.environ.copy()
        for key in ["FEAT_DSPARK", "DSPARK_CUDAGRAPH_CAPTURE_SIZES", "DSPARK_MAX_CUDAGRAPH_CAPTURE_SIZE"]:
            env.pop(key, None)
        env.update(overrides)
        result = subprocess.run(["bash", "-c", shell], env=env, check=True, capture_output=True, text=True)
        return json.loads(result.stdout)

    def test_baseline_is_unchanged(self):
        for feature in ["0", ""]:
            with self.subTest(feature=feature):
                self.assertEqual(self.capture_args(FEAT_DSPARK=feature, DSPARK_CUDAGRAPH_CAPTURE_SIZES="8 16", DSPARK_MAX_CUDAGRAPH_CAPTURE_SIZE="16"), self.base_args)
        self.assertEqual(self.capture_args(), self.base_args)

    def test_dspark_defaults(self):
        self.assertEqual(self.capture_args(FEAT_DSPARK="1"), self.base_args + ["--vllm-cudagraph-capture-sizes", "8", "16", "24", "32", "40", "48", "--vllm-max-cudagraph-capture-size", "48"])
        self.assertEqual(self.capture_args(FEAT_DSPARK="1", DSPARK_CUDAGRAPH_CAPTURE_SIZES="", DSPARK_MAX_CUDAGRAPH_CAPTURE_SIZE=""), self.base_args)

    def test_start_wrapper_honors_explicit_feature_switch(self):
        script = Path(__file__).resolve().parents[1] / "scripts/start_sync_hybrid.sh"
        source = script.read_text()
        launch = 'bash "${SCRIPT_DIR}/run-qwen36-35b-polar-multi-pd.sh"'
        self.assertEqual(source.count(launch), 1)
        stub = shlex.join([sys.executable, "-c", 'import os;print(os.environ["FEAT_DSPARK"])'])
        source = source.replace(launch, stub)
        for value, expected in [(None, "1"), ("0", "0"), ("1", "1")]:
            with self.subTest(value=value):
                env = os.environ.copy()
                env.pop("FEAT_DSPARK", None)
                if value is not None:
                    env["FEAT_DSPARK"] = value
                result = subprocess.run(["bash", "-c", source], cwd=script.parent, env=env, check=True, capture_output=True, text=True)
                self.assertEqual(result.stdout.strip(), expected)

    def test_both_overrides(self):
        actual = self.capture_args(FEAT_DSPARK="1", DSPARK_CUDAGRAPH_CAPTURE_SIZES="8 16 24 32 40 48", DSPARK_MAX_CUDAGRAPH_CAPTURE_SIZE="48")
        self.assertEqual(actual, self.base_args + ["--vllm-cudagraph-capture-sizes", "8", "16", "24", "32", "40", "48", "--vllm-max-cudagraph-capture-size", "48"])

    def test_max_only(self):
        self.assertEqual(self.capture_args(FEAT_DSPARK="1", DSPARK_CUDAGRAPH_CAPTURE_SIZES="", DSPARK_MAX_CUDAGRAPH_CAPTURE_SIZE="48"), self.base_args + ["--vllm-max-cudagraph-capture-size", "48"])

    def test_sizes_only(self):
        self.assertEqual(self.capture_args(FEAT_DSPARK="1", DSPARK_CUDAGRAPH_CAPTURE_SIZES="8 16", DSPARK_MAX_CUDAGRAPH_CAPTURE_SIZE=""), self.base_args + ["--vllm-cudagraph-capture-sizes", "8", "16"])


if __name__ == "__main__":
    unittest.main()
