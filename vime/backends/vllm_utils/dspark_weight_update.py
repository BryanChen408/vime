"""Independent DSpark reload protocol over vLLM collective_rpc.

No native policy lifecycle method is overridden. The transfer engine transports
checkpoint tensors; the drafter's own load_weights handles inference TP layouts.
"""

import torch


class DSparkWeightUpdateWorkerMixin:
    def vime_dspark_check_weight_update(self):
        speculative = getattr(self.vllm_config, "speculative_config", None)
        if getattr(speculative, "method", None) != "dspark":
            raise RuntimeError("DSpark sync requires a running method=dspark inference engine")
        draft = getattr(getattr(self.model_runner, "drafter", None), "model", None)
        policy = self.model_runner.model
        if draft is None or draft is policy or not callable(getattr(draft, "load_weights", None)):
            raise RuntimeError(
                "DSpark inference model/loader is unavailable; install compatible vLLM/Ascend DSpark support"
            )
        if getattr(draft, "quant_config", None) is not None:
            raise RuntimeError("DSpark draft reload currently requires unquantized weights")
        # A shared embedding/head must not turn draft reload into a policy write.
        policy_storage = {(p.device, p.untyped_storage().data_ptr()) for p in policy.parameters() if p.numel()}
        for p in draft.parameters():
            if p.numel() and (p.device, p.untyped_storage().data_ptr()) in policy_storage:
                raise RuntimeError("DSpark draft parameters alias policy storage")
        if getattr(self, "weight_transfer_engine", None) is None:
            raise RuntimeError("DSpark weight transfer engine is not initialized")
        return {"dspark_protocol": 1, "ok": True}

    def vime_dspark_start_weight_update(self, manifest, weight_version):
        self.vime_dspark_check_weight_update()
        if getattr(self, "_weight_update_active", False) or getattr(self, "_vime_dspark_session", None):
            raise RuntimeError("A weight update is already active")
        expected = {}
        for item in manifest:
            name = item["name"]
            if name in expected or not name or "draft_model" in name.split("."):
                raise ValueError("Invalid or duplicate DSpark checkpoint parameter name")
            expected[name] = (list(item["shape"]), item["dtype"])
        if not expected:
            raise ValueError("DSpark manifest must not be empty")
        self._vime_dspark_session = {
            "expected": expected,
            "seen": set(),
            "failed": False,
            "version": str(weight_version),
        }
        # Reuse the native busy flag so a policy start cannot overlap this session.
        self._weight_update_active = True
        return {"dspark_protocol": 1, "ok": True, "weight_version": str(weight_version)}

    def vime_dspark_update_weights(self, update_info):
        session = getattr(self, "_vime_dspark_session", None)
        if not session or session["failed"]:
            raise RuntimeError("No healthy DSpark weight update session")
        try:
            names = update_info["names"]
            if not names or len(names) != len(set(names)):
                raise ValueError("Empty/duplicate DSpark chunk")
            for name, shape, dtype in zip(names, update_info["shapes"], update_info["dtype_names"], strict=True):
                if name in session["seen"] or session["expected"].get(name) != (list(shape), dtype):
                    raise ValueError(f"Unexpected, repeated or incompatible DSpark tensor: {name}")
            typed = self.weight_transfer_engine.parse_update_info(update_info)
            received = set()

            def load(weights):
                # IPC and broadcast engines may expose borrowed/reused storage.
                weights = [(name, tensor.clone()) for name, tensor in weights]
                for name, tensor in weights:
                    metadata = (list(tensor.shape), str(tensor.dtype).removeprefix("torch."))
                    if name not in names or name in received or session["expected"].get(name) != metadata:
                        raise ValueError(f"DSpark received tensor does not match manifest: {name}")
                from vllm.config import set_current_vllm_config

                with set_current_vllm_config(self.vllm_config), torch.device(self.device), torch.no_grad():
                    loaded = self.model_runner.drafter.model.load_weights(weights=iter(weights))
                if not isinstance(loaded, set) or (weights and not loaded):
                    raise RuntimeError("DSpark inference loader must report the parameters actually loaded")
                received.update(name for name, _ in weights)

            self.weight_transfer_engine.receive_weights(typed, load_weights=load)
            self._vime_dspark_synchronize()
            if received != set(names):
                raise RuntimeError("DSpark transfer did not deliver every advertised tensor")
            session["seen"].update(received)
        except Exception:
            session["failed"] = True
            raise
        return {"dspark_protocol": 1, "ok": True, "weight_version": session["version"]}

    def _vime_dspark_synchronize(self):
        device = torch.device(self.device)
        if device.type != "cpu":
            torch.get_device_module(device).synchronize()

    def vime_dspark_finish_weight_update(self):
        session = getattr(self, "_vime_dspark_session", None)
        if not session or session["failed"]:
            raise RuntimeError("No healthy DSpark session to finish")
        missing = session["expected"].keys() - session["seen"]
        if missing:
            session["failed"] = True
            raise RuntimeError(f"Incomplete DSpark reload, missing: {sorted(missing)}")
        self._vime_dspark_synchronize()
        version = session["version"]
        self._vime_dspark_session = None
        self._weight_update_active = False
        return {"dspark_protocol": 1, "ok": True, "weight_version": version}

    def vime_dspark_abort_weight_update(self):
        # No rollback: caller must keep generation paused and resend a complete update.
        if getattr(self, "_vime_dspark_session", None):
            self._vime_dspark_synchronize()
            self._vime_dspark_session = None
            self._weight_update_active = False
        return {"dspark_protocol": 1, "ok": True}


class DSparkEngineWeightSyncMixin:
    """Actor-side transaction; publish one version only after both model updates."""

    def _dspark_rpc(self, method, **kwargs):
        if self.node_rank != 0:
            return {"ok": True, "skipped": True}
        result = self._make_request("collective_rpc", {"method": method, "kwargs": kwargs})
        workers = result.get("results", []) if isinstance(result, dict) else []
        if not workers or any(
            not isinstance(r, dict) or r.get("dspark_protocol") != 1 or r.get("ok") is not True for r in workers
        ):
            raise RuntimeError(f"Missing DSpark worker acknowledgements for {method}")
        version = getattr(self, "_dspark_transaction", None)
        if version and method in (
            "vime_dspark_start_weight_update",
            "vime_dspark_update_weights",
            "vime_dspark_finish_weight_update",
        ):
            if any(r.get("weight_version") != version["version"] for r in workers):
                raise RuntimeError("DSpark worker acknowledged the wrong weight version")
        return result

    def prepare_dspark_weight_sync(self, weight_version):
        if getattr(self, "_dspark_transaction", None):
            raise RuntimeError("DSpark sync is already pending; abort before retry")
        self._dspark_rpc("vime_dspark_check_weight_update")
        self._dspark_transaction = {
            "version": str(weight_version),
            "target": None,
            "policy_done": False,
            "draft_done": False,
        }
        self._dspark_sync_failed = False
        return {"ok": True}

    def start_draft_weight_update(self, manifest):
        state = getattr(self, "_dspark_transaction", None)
        if not state or not state["policy_done"] or state["draft_done"] or state["target"] is not None:
            raise RuntimeError("DSpark draft update requires a completed policy session")
        state["target"] = "draft"
        return self._dspark_rpc("vime_dspark_start_weight_update", manifest=manifest, weight_version=state["version"])

    def validate_dspark_weight_sync(self):
        state = getattr(self, "_dspark_transaction", None)
        if not state or state["target"] is not None or not (state["policy_done"] and state["draft_done"]):
            raise RuntimeError("Policy and draft must both finish before committing DSpark sync")
        return {"ok": True}

    def commit_dspark_weight_sync(self):
        self.validate_dspark_weight_sync()
        self._weight_version = self._draft_weight_version = self._dspark_transaction["version"]
        self._dspark_transaction = None
        self._dspark_sync_failed = False
        return {"ok": True, "weight_version": self._weight_version}

    def abort_dspark_weight_sync(self):
        self._dspark_sync_failed = True
        try:
            return self._dspark_rpc("vime_dspark_abort_weight_update")
        finally:
            self._dspark_transaction = None

    def _dspark_record_weight_version(self, version):
        state = getattr(self, "_dspark_transaction", None)
        if state:
            if state["target"] not in ("policy", "draft") or (
                version is not None and str(version) != state["version"]
            ):
                raise RuntimeError("DSpark chunk is outside its versioned update session")
        elif version is not None:
            self._weight_version = str(version)
