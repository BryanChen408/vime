#!/usr/bin/env python3
"""Rollout 实时性能采样器:周期性抓取引擎吞吐 + polar session 状态,追加写 JSONL。

数据源:
  - vllm metrics monitor (/api/metrics): 每引擎 generation 吞吐/running/waiting/总量
  - polar observer (/api/state): session 级 decode 吞吐 + gateway 池深度/在飞数

用法:
  python3 tools/rollout_perf_sampler.py --out /home/docker/logs/perf_<run>.jsonl \
      --interval 5 [--observer http://80.48.5.66:18189] [--monitor http://127.0.0.1:5000]

每行一个采样点:{"ts", "engines": {...}, "polar": {...}}。失败采样记 error 字段不中断。
"""

import argparse
import json
import time

import httpx


def fetch(client: httpx.Client, url: str) -> dict | None:
    try:
        r = client.get(url, timeout=4.0)
        r.raise_for_status()
        return r.json()
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {exc}"}


def compact_engine_metrics(d: dict) -> dict:
    if not isinstance(d, dict) or "engines" not in d:
        return {"error": d}
    per_engine = [
        {
            "key": e.get("key"),
            "alive": e.get("alive"),
            "throughput": round(float(e.get("throughput") or 0), 1),
            "running": e.get("running"),
            "waiting": e.get("waiting"),
        }
        for e in d.get("engines", [])
    ]
    combined = d.get("combined") or {}
    return {
        "combined_throughput": round(float(combined.get("throughput") or 0), 1),
        "combined_running": combined.get("running"),
        "combined_waiting": combined.get("waiting"),
        "per_engine": per_engine,
    }


def compact_polar_state(d: dict) -> dict:
    if not isinstance(d, dict) or "gateway_health" not in d:
        return {"error": d}
    gh = d.get("gateway_health") or {}
    metrics = gh.get("metrics") or {}
    sessions = d.get("sessions") or []
    tps = []
    for s in sessions:
        cm = s.get("completion_metrics") or {}
        v = cm.get("completion_tokens_per_second")
        if v is not None:
            tps.append(round(float(v), 1))
    return {
        "run_inflight": metrics.get("run_inflight"),
        "ready_depth": metrics.get("ready_depth"),
        "init_queue_depth": metrics.get("init_queue_depth"),
        "postrun_inflight": metrics.get("postrun_inflight"),
        "active_status_counts": gh.get("active_status_counts"),
        "n_sessions_tracked": len(sessions),
        "session_decode_tps_mean": round(sum(tps) / len(tps), 1) if tps else None,
        "session_decode_tps_sum": round(sum(tps), 1) if tps else None,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True, help="输出 JSONL 路径")
    ap.add_argument("--interval", type=float, default=5.0, help="采样间隔秒")
    ap.add_argument("--observer", default="http://80.48.5.66:18189", help="polar observer 地址")
    ap.add_argument("--monitor", default="http://127.0.0.1:5000", help="vllm metrics monitor 地址")
    args = ap.parse_args()

    with open(args.out, "a", buffering=1) as f, httpx.Client() as client:
        f.write(
            json.dumps(
                {"ts": time.time(), "event": "sampler_start", "interval": args.interval,
                 "observer": args.observer, "monitor": args.monitor},
                ensure_ascii=False,
            )
            + "\n"
        )
        while True:
            t0 = time.time()
            engines = compact_engine_metrics(fetch(client, f"{args.monitor}/api/metrics"))
            polar = compact_polar_state(fetch(client, f"{args.observer}/api/state"))
            f.write(
                json.dumps({"ts": t0, "engines": engines, "polar": polar}, ensure_ascii=False) + "\n"
            )
            time.sleep(max(0.0, args.interval - (time.time() - t0)))


if __name__ == "__main__":
    main()
