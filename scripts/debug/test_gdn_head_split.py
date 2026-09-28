"""[探针1] GDN chunk_gated_delta_rule 头切分数值不变性 (单卡 NPU)

问题: CP16 下 GDN ulysses 每 rank 只有 1 个 k-head(经 repeat_interleave 后 2 个 v-head 对齐),
CP8 为 2 个 k-head(4 v-head), CP1 为全量 16/32。
若 kernel 是逐头精确的, 三种切分应给出**逐位一致**的对应头输出;
若差异随切分增大, 则找到 CP16 abs_diff 4x 抬升的数值来源。

判读:
  rel_err(cp8)  ≈ 0     -> 头切分精确, GDN-CP 不是 CP16 问题来源
  rel_err 随切分度数增长 -> GDN kernel 头数敏感, CP16 问题实锤在 GDN

用法: 在任一空闲 NPU 卡上 ASCEND_RT_VISIBLE_DEVICES=<free> python3 test_gdn_head_split.py
"""
import torch
import torch_npu  # noqa: F401
import fla_npu  # noqa: F401  # 注册 npu_recompute_w_u_fwd / npu_chunk_gated_delta_rule_fwd_h 等自定义算子

torch.manual_seed(0)

B, T, HK, HV, DK, DV = 1, 8192, 16, 32, 128, 128
REP = HV // HK  # 2: vime 在进 kernel 前把 q/k repeat_interleave 到 HV 头

from mindspeed.ops.chunk_gated_delta_rule import chunk_gated_delta_rule  # noqa: E402


def run_cgdr(q, k, v, g, beta, cu):
    out, _ = chunk_gated_delta_rule(
        q, k, v, g=g, beta=beta,
        initial_state=None, output_final_state=False,
        use_qk_l2norm_in_kernel=True, cu_seqlens=cu,
    )
    return out


def main():
    dev = "npu"
    # 与线上同分布量级: hidden 经 in_proj 后 ~N(0,1), g<0 (log 衰减), beta∈(0,1)
    q32 = torch.randn(B, T, HV, DK, dtype=torch.float32, device=dev)
    k32 = torch.randn(B, T, HV, DK, dtype=torch.float32, device=dev)
    v = torch.randn(B, T, HV, DV, dtype=torch.float32, device=dev).bfloat16()
    q = q32.bfloat16()
    k = k32.bfloat16()
    g = (-0.1 * torch.rand(B, T, HV, dtype=torch.float32, device=dev) - 0.001)
    beta = torch.rand(B, T, HV, dtype=torch.float32, device=dev) * 0.9 + 0.05
    cu = torch.tensor([0, T], dtype=torch.long, device=dev)

    out_full = run_cgdr(q, k, v, g, beta, cu).float()  # [B,T,HV,DV]

    # 模拟 CP 头切分: n_split 份, 每份 HK/n_split 个 k-head (repeat 后 HV/n_split 头)
    for n_split in (2, 4, 8, 16):
        h_per = HV // n_split
        outs = []
        for i in range(n_split):
            sl = slice(i * h_per, (i + 1) * h_per)
            outs.append(run_cgdr(
                q[:, :, sl].contiguous(), k[:, :, sl].contiguous(), v[:, :, sl].contiguous(),
                g=g[:, :, sl].contiguous(), beta=beta[:, :, sl].contiguous(), cu=cu,
            ).float())
        out_split = torch.cat(outs, dim=2)
        diff = (out_split - out_full).abs()
        denom = out_full.abs().mean()
        print(
            f"n_split={n_split:2d} (CP{n_split} 等效): "
            f"max|d|={diff.max().item():.3e}  mean|d|={diff.mean().item():.3e}  "
            f"rel_mean={(diff.mean() / denom).item():.3e}  "
            f"bitexact={bool((diff == 0).all())}"
        )


if __name__ == "__main__":
    main()
