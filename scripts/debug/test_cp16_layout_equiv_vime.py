"""CP16/CP8 布局等价性验证(vime 版,纯 CPU)。

复刻 slime_zxp/tests/test_cp_layout_equiv_cpu.py 的不变量,直接对
/workspace/vime/vime_plugins/models/gdn_cp_utils.py 跑 cp=8/16:
  A. gather_dup 路:各 rank 本地流 un-zigzag 重排 → 自然序
  B. ulysses 路:a2a rank-major 拼接 + undo_attention_load_balancing_thd → 自然序
  C. 两条路一致且都 == 自然序
另外验证 slice_with_cp 与 thd_get_partitioned_indices_torch 的散点一致性。
"""
import sys
import types

import torch


class _Stub:
    def __getattr__(self, k):
        return _Stub()

    def __call__(self, *a, **k):
        return _Stub()


for name in [
    "megatron",
    "megatron.core",
    "megatron.core.tensor_parallel",
    "megatron.core.ssm",
    "megatron.core.ssm.mamba_context_parallel",
]:
    sys.modules.setdefault(name, _Stub())

_SRC = open("/workspace/vime/vime_plugins/models/gdn_cp_utils.py").read()
_g = {"torch": torch, "__name__": "_gdn_cp_pure"}
exec(_SRC, _g)
thd = _g["thd_get_partitioned_indices_torch"]
undo_thd = _g["undo_attention_load_balancing_thd"]


def slice_with_cp_local(tokens, cp_rank, cp_size):
    """vime cp_utils.slice_with_cp 的纯函数复刻(zigzag)。"""
    token_len = len(tokens)
    chunk_size = (token_len + 2 * cp_size - 1) // (2 * cp_size)
    pad = 2 * cp_size * chunk_size - token_len
    tokens = torch.nn.functional.pad(tokens, (0, pad), value=-1.0)
    s1, e1 = chunk_size * cp_rank, chunk_size * (cp_rank + 1)
    s2, e2 = chunk_size * (2 * cp_size - cp_rank - 1), chunk_size * (2 * cp_size - cp_rank)
    return torch.cat([tokens[s1:e1], tokens[s2:e2]])


def check(cp_size, raw_lens):
    # data.py: 每条 slice_with_cp(pad 到 2cp*chunk) 后本 rank 拼接; cu = local 累计 * cp
    seqs = [torch.arange(0.0, L) for L in raw_lens]
    local_lists = [[slice_with_cp_local(s, r, cp_size) for s in seqs] for r in range(cp_size)]
    local_streams = [torch.cat(parts) for parts in local_lists]

    # vime data.py 口径: cu_seqlens_gdn = local_cumsum * cp (padded, 含 leading 0)
    local_cu = [0]
    for p in local_lists[0]:
        local_cu.append(local_cu[-1] + p.numel())
    cu_padded = [c * cp_size for c in local_cu]
    total_pad = cu_padded[-1]

    # ulysses 路: a2a CP->HP 等价于 rank-major 拼接, 然后 undo_thd 还原
    rank_major = torch.cat(local_streams, dim=0)
    y_ulysses = undo_thd(rank_major, torch.tensor(cu_padded), cp_size)

    # 自然序参照: 各序列 pad 到 2cp*chunk 后顺序拼接(pad 位置值为 -1)
    padded_seqs = []
    for s in seqs:
        L = s.numel()
        chunk = (L + 2 * cp_size - 1) // (2 * cp_size)
        padded = torch.nn.functional.pad(s, (0, 2 * cp_size * chunk - L), value=-1.0)
        padded_seqs.append(padded)
    natural = torch.cat(padded_seqs)

    # gather_dup 路: un-zigzag 复刻(hf_attention 126-143 口径)
    cu = [int(x) for x in cu_padded]
    lcu = [c // cp_size for c in cu]
    whole = []
    for i in range(len(cu) - 1):
        seqlen = cu[i + 1] - cu[i]
        chunk_size = seqlen // 2 // cp_size
        early = [local_streams[r][lcu[i]: lcu[i] + chunk_size] for r in range(cp_size)]
        late = [local_streams[r][lcu[i] + chunk_size: lcu[i + 1]] for r in range(cp_size)][::-1]
        whole.extend(early + late)
    y_gather_dup = torch.cat(whole, dim=0)

    # thd 散点与 slice_with_cp 一致性
    thd_match = True
    for r in range(cp_size):
        idx = thd(torch.tensor(cu_padded), total_pad, cp_size, r)
        if not torch.equal(rank_major[idx.numel() * 0:0].new_zeros(0), torch.zeros(0)):
            pass
        if not torch.equal(natural.index_select(0, idx), local_streams[r]):
            thd_match = False

    ul_ok = torch.equal(y_ulysses, natural)
    gd_ok = torch.equal(y_gather_dup, natural)
    return ul_ok and gd_ok and thd_match, dict(ulysses=ul_ok, gather_dup=gd_ok, thd=thd_match)


def main():
    cases = [
        (2, [8, 12, 4]),
        (8, [10000, 9000, 12345]),
        (16, [10000, 9000, 12345]),
        (16, [10016, 626, 32, 7777]),
        (16, [313 * 32, 282 * 32]),
        (16, [100]),          # 极短序列: chunk=4, pad 到 128
        (16, [33, 31]),       # 奇数长度
    ]
    all_ok = True
    for cp, lens in cases:
        ok, detail = check(cp, lens)
        all_ok &= ok
        print(f"cp={cp} lens={lens}: {detail} -> {'PASS' if ok else 'FAIL'}")
    print("vime CP16 布局等价(ulysses ⟺ gather_dup ⟺ 自然序):", "ALL PASS" if all_ok else "FAIL")
    assert all_ok


if __name__ == "__main__":
    main()
