"""[探针2] ring attention 在线 softmax 合并链的结构性数值误差 (纯 CPU)

问题: ring CP 下, 每个 Q 块的输出是 2cp-1 次部分注意力在线合并(bf16 累积)。
cp8→cp16 合并次数翻倍。本脚本在 CPU 上用"逐块精确部分 + bf16 在线合并"
模拟该结构, 测量合并误差随 cp 的缩放:

  若 err(cp16)/err(cp8) ≈ 2  -> ring 误差 ~线性于跳数, 不足以解释 0.0236→0.098 (4x)
  若比值 ≈ 4 或更高          -> ring 结构本身即可解释 CP16 抬升

对照: 同数据单遍精确注意力 (fp64 计算后转 bf16)。
"""
import torch

torch.manual_seed(0)

L, D = 32768, 128
DTYPE = torch.bfloat16


def exact_attn(q, k, v, dtype):
    """单遍精确注意力: fp64 内算 softmax, 输出转 dtype。"""
    s = (q.double() @ k.double().transpose(-1, -2)) / (D ** 0.5)
    t = q.shape[0]
    tk = k.shape[0]
    mask = torch.triu(torch.ones(t, tk, dtype=torch.bool), diagonal=1 + (tk - t))
    s = s.masked_fill(mask, float("-inf"))
    o = torch.softmax(s, dim=-1) @ v.double()
    return o.to(dtype)


def block_partial(q, k, v, dtype):
    """部分块注意力: 返回 (m, s, o) — fp32 统计 + dtype 输出, 模拟 npu_fusion_attention。"""
    s = (q.double() @ k.double().transpose(-1, -2)) / (D ** 0.5)
    m = s.max(dim=-1, keepdim=True).values
    e = torch.exp(s - m)
    ss = e.sum(dim=-1, keepdim=True)
    o = e @ v.double()
    return m.float(), ss.float(), o.to(dtype)


def merge(m1, s1, o1, m2, s2, o2, dtype):
    """在线 softmax 合并: 输出张量保持在 dtype(=bf16) — 模拟 ring 的逐跳舍入。"""
    m = torch.maximum(m1, m2)
    sc1 = torch.exp(m1 - m)
    sc2 = torch.exp(m2 - m)
    s = s1 * sc1 + s2 * sc2
    o = (o1.float() * sc1 + o2.float() * sc2)
    return m, s, o.to(dtype)


def ring_sim(q, k, v, cp, dtype):
    """zigzag ring: 全序列切成 2cp 块; 模拟"Q 全序列 vs KV 逐块"的合并链。

    每个 Q token 的因果可见 KV 块按序合并(与 ring 跳数同量级: 末尾块合并 2cp-1 次)。
    """
    nb = 2 * cp
    cb = L // nb  # 每块长度
    q64, k64, v64 = q.double(), k.double(), v.double()

    out = torch.zeros(L, D, dtype=dtype)
    for qb in range(nb):
        qs, qe = qb * cb, (qb + 1) * cb
        qq = q64[qs:qe]
        # 因果: Q 块 qb 可见 KV 块 0..qb; 按 ring 到达顺序(就近优先, 等价打乱合并序)
        order = list(range(qb, -1, -1))
        m_run, s_run, o_run = None, None, None
        for kb in order:
            kk = k64[kb * cb:(kb + 1) * cb]
            vv = v64[kb * cb:(kb + 1) * cb]
            # 块内因果: 仅 qb==kb 的对角块需要上三角掩码
            s = (qq @ kk.transpose(-1, -2)) / (D ** 0.5)
            if kb == qb:
                mask = torch.triu(torch.ones(cb, cb, dtype=torch.bool), diagonal=1)
                s = s.masked_fill(mask, float("-inf"))
            m = s.max(dim=-1, keepdim=True).values.float()
            e = torch.exp(s - m.double())
            ss = e.sum(dim=-1, keepdim=True).float()
            o = (e @ vv).to(dtype)
            if m_run is None:
                m_run, s_run, o_run = m, ss, o
            else:
                m_run, s_run, o_run = merge(m_run, s_run, o_run, m, ss, o, dtype)
        out[qs:qe] = (o_run.float() / s_run).to(dtype)
    return out


def main():
    q = torch.randn(L, D, dtype=DTYPE)
    k = torch.randn(L, D, dtype=DTYPE)
    v = torch.randn(L, D, dtype=DTYPE)

    # 单遍参考(fp64 内部, 等价"引擎单 kernel")
    ref = exact_attn(q, k, v, torch.float64)

    print(f"L={L} D={D} dtype={DTYPE}")
    base = None
    for cp in (2, 4, 8, 16):
        got = ring_sim(q, k, v, cp, DTYPE).double()
        err = (got - ref).abs()
        rel = (err.mean() / ref.abs().mean()).item()
        if base is None:
            base = rel
        print(f"cp={cp:2d}: mean|err|={err.mean().item():.4e}  rel={rel:.3e}  "
              f"vs_cp2={rel / base:.2f}x  max|err|={err.max().item():.4e}")


if __name__ == "__main__":
    main()
