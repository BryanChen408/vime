"""[探针B] 单卡复刻 MindSpeed zigzag ring 全注意力路径(真实 kernel),测 CP8 vs CP16 结构误差

不重跑训练、不要多卡:在**一张 NPU** 上按 ring_context_parallel.py 的真实调度,
对单条序列逐跳调用 torch_npu.npu_fusion_attention(与线上同 kernel、同 sparse_mode、
同 bf16 逐跳合并语义 forward_update_without_fused),与单遍全量注意力对照。

回答的问题:真实 kernel 下,ring 结构误差从 CP8(7 跳)到 CP16(15 跳)放大多少?
  - 若 ≈1.2-1.5x:ring 无罪,CP16 的 4x 抬升必在别处(GDN/数据/拓扑);
  - 若 ≈3-4x:ring 真实 kernel 误差超线性,主因锁定全注意力 ring。

用法:ASCEND_RT_VISIBLE_DEVICES=<free> python3 /tmp/sim_ring_real_kernel.py [L]
"""
import sys

import torch
import torch_npu  # noqa: F401

L = int(sys.argv[1]) if len(sys.argv) > 1 else 32768
HQ, HKV, D = 16, 2, 128
DTYPE = torch.bfloat16
DEV = "npu"


def fa(q, k, v, mask, pre, nxt, sparse, qlen, kvlen, kvis=None, causal_offset=0, need_stats=True):
    """kernel 出精确 bf16 out; 统计(m,s)用输入自算 fp32(与 kernel 同输入同可见域).
    kvis: 该跳可见的 KV 因果上限掩码(行= Q 位置的下标上限), None=全可见."""
    outs = torch.ops.npu.npu_fusion_attention(
        q, k, v, HQ, "TND",
        pse=None, padding_mask=None, atten_mask=mask,
        scale=1.0 / (D ** 0.5), pre_tockens=pre, next_tockens=nxt,
        keep_prob=1.0, inner_precise=0, sparse_mode=sparse,
        actual_seq_qlen=qlen, actual_seq_kvlen=kvlen,
    )
    o = outs[0]
    if not need_stats:
        return o, None, None
    # 自算统计: sc[t,h,j] = q[t,h]·k[j,h(gqa)]/sqrt(D)
    kk = k.repeat_interleave(HQ // HKV, dim=1).float()
    sc = torch.einsum("thd,shd->ths", q.float(), kk) / (D ** 0.5)   # [T,HQ,S]
    if causal_offset is not None and kvis is None:
        t = q.shape[0]
        s_ = k.shape[0]
        row_idx = torch.arange(t, device=DEV).unsqueeze(1)
        col_idx = torch.arange(s_, device=DEV).unsqueeze(0)
        sc = sc.masked_fill((col_idx > row_idx + causal_offset).unsqueeze(1), float("-inf"))
    m = sc.max(dim=-1).values                                        # [T,HQ]
    e = torch.exp(sc - m.unsqueeze(-1))
    s = e.sum(-1)
    return o, m, s


def stats_lane(x):
    return x.float()  # 自算统计已是 [T,HQ]


def merge(prev, cur):
    """forward_update_without_fused(TND) 语义: kernel 输出已是归一化的 out=(e@v)/s,
    合并 = 归一化输出按 s_i·exp(m_i-m)/s_total 加权; 统计保持 fp32, 输出每跳落 bf16。"""
    (m1, s1, o1) = prev
    (m2, s2, o2) = cur
    m = torch.maximum(m1, m2)
    sc1 = torch.exp(m1 - m)
    sc2 = torch.exp(m2 - m)
    s = s1 * sc1 + s2 * sc2
    w1 = (s1 * sc1 / s).unsqueeze(-1)
    w2 = (s2 * sc2 / s).unsqueeze(-1)
    o = (o1.float() * w1 + o2.float() * w2).to(DTYPE)
    return m, s, o


def ring_once(q, k, v, cp):
    """单序列 zigzag ring:返回全序列输出 [L,HQ,D](自然序)。"""
    nb = 2 * cp
    cb = L // nb
    mask2048 = torch.triu(torch.ones(2048, 2048, dtype=torch.bool, device=DEV), diagonal=1)

    # 各 rank 的本地流(zigzag): [chunk_r | chunk_{nb-1-r}]
    def chunk(x, b):
        return x[b * cb:(b + 1) * cb]

    q_local = [torch.cat([chunk(q, r), chunk(q, nb - 1 - r)]) for r in range(cp)]
    k_local = [torch.cat([chunk(k, r), chunk(k, nb - 1 - r)]) for r in range(cp)]
    v_local = [torch.cat([chunk(v, r), chunk(v, nb - 1 - r)]) for r in range(cp)]

    out_nat = torch.zeros(L, HQ, D, dtype=DTYPE, device=DEV)
    for r in range(cp):
        ql = q_local[r]
        # 诊断 hop(kv==r): 全本地流, 带因果 mask
        o, m_, s_ = fa(ql, k_local[r], v_local[r], mask2048, 2 * cb, 0, 3, [2 * cb], [2 * cb], causal_offset=0)
        run = (stats_lane(m_), stats_lane(s_), o)
        run_tail = None  # tail 半边的独立合并链
        # kv = r-1 .. 0: 全 Q vs 对方前半 chunk
        for kv in range(r - 1, -1, -1):
            kh, vh = k_local[kv][:cb], v_local[kv][:cb]
            o, m_, s_ = fa(ql, kh, vh, None, cb, cb, 0, [2 * cb], [cb], kvis=True)
            run = merge(run, (stats_lane(m_), stats_lane(s_), o))
        # kv = cp-1 .. r+1: 仅 tail Q vs 对方全流
        for kv in range(cp - 1, r, -1):
            kh, vh = k_local[kv], v_local[kv]
            qt = ql[cb:]
            o, m_, s_ = fa(qt, kh, vh, None, 2 * cb, 2 * cb, 0, [cb], [2 * cb], kvis=True)
            cur = (stats_lane(m_), stats_lane(s_), o)
            # 与 tail 行现有累积合并: tail 行的基线 = 对角 hop + 前半 hops 已并入 run
            if run_tail is None:
                # 从 run 中拆出 tail 行作为基线
                run_tail = (run[0][cb:], run[1][cb:], run[2][cb:])
            run_tail = merge(run_tail, cur)
        # 收尾: 前半行取 run, tail 行取 run_tail(若存在)
        final = run[2]
        if run_tail is not None:
            final = torch.cat([run[2][:cb], run_tail[2]], dim=0)
        out_nat[r * cb:(r + 1) * cb] = final[:cb]
        out_nat[(nb - 1 - r) * cb:(nb - r) * cb] = final[cb:]
    return out_nat


def main():
    torch.manual_seed(0)
    q = torch.randn(L, HQ, D, dtype=DTYPE, device=DEV)
    k = torch.randn(L, HKV, D, dtype=DTYPE, device=DEV)
    v = torch.randn(L, HKV, D, dtype=DTYPE, device=DEV)
    # 重尾化: 每个 head 随机 4 个维度放大 8x (massive activations); 前 4 个位置作 sink
    for h in range(HQ):
        dims = torch.randperm(D)[:4]
        q[:, h, dims] *= 8.0
    for h in range(HKV):
        dims = torch.randperm(D)[:4]
        k[:, h, dims] *= 8.0
    k[:4] *= 3.0  # sink: 起始位置 logit 偏大

    # 单遍参考(同 kernel, 等价引擎): 整序列因果 sparse_mode=2
    mask2048 = torch.triu(torch.ones(2048, 2048, dtype=torch.bool, device=DEV), diagonal=1)
    ref, _, _ = fa(q, k, v, mask2048, L, 0, 2, [L], [L], need_stats=False)
    ref = ref.float()

    print(f"L={L} HQ={HQ} HKV={HKV} D={D} bf16, 单卡真实 kernel ring 复刻")
    base = None
    for cp in (2, 4, 8, 16):
        got = ring_once(q, k, v, cp).float()
        err = (got - ref).abs()
        rel = (err.mean() / ref.abs().mean()).item()
        base = base or rel
        # 按 2cp 块统计误差, 看是否随块位置(合并链长)增长
        nb = 2 * cp
        cb = L // nb
        blk = [err[b * cb:(b + 1) * cb].mean().item() for b in range(nb)]
        prof = " ".join(f"{b:.1e}" for b in blk[:: max(1, nb // 8)])
        print(f"cp={cp:2d}: rel={rel:.3e} (vs_cp2={rel / base:.2f}x) max={err.max().item():.3e}")
        print(f"        块位误差剖面(抽样): {prof}")


if __name__ == "__main__":
    main()
