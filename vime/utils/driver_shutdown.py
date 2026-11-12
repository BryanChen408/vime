"""Driver-only interrupt handling; never stop a shared Ray cluster."""
import logging
import signal

import ray

logger = logging.getLogger(__name__)


def _terminate(signum, _frame):
    raise SystemExit(128 + signum)


def install_driver_signal_handlers():
    # torch_npu graph backends replace these with handlers that install SIG_IGN.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, _terminate)


def cleanup_interrupted_driver(args, resources):
    """Close this Polar run before destroying its inference and training workers."""
    try:
        if getattr(args, "polar_policy_transition_enabled", False):
            from vime_bridge.rollout import interrupt_rollout
            try:
                interrupt_rollout(args)
            except Exception:
                logger.exception("Polar interrupt cleanup not confirmed; manual run cleanup may be required")
        engines = resources.get("engines", [])
        pending = []
        for engine in engines:
            try:
                pending.append(engine.shutdown.remote())
            except Exception:
                logger.exception("Could not request owned inference engine shutdown")
        if pending:
            try:
                ray.get(pending, timeout=60)
            except Exception:
                logger.exception("Owned engine shutdown incomplete; ending the owning Ray job")
    finally:
        # This disconnects only this driver/job. No global ray stop or process-name kill.
        if ray.is_initialized():
            manager = resources.get("rollout_manager")
            if manager is not None:
                try:
                    ray.kill(manager, no_restart=True)
                except Exception:
                    logger.exception("Could not stop this run's rollout manager")
            ray.shutdown()
