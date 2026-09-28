# CP16 abs_diff 抬升调查 · 交接文档(2026-09-23)

> 交接目标：继续定位"CP16 下训推 abs_diff 恒定 4×"的根因。
> 本文档自包含：证据、已排除项（及证明方式）、剩余嫌疑、可直接执行的下一步、环境坑。
> 配套文档:`vime/docs/design/train_inference_consistency_abs_diff.md`(完整调查史与操作手册)。
> 探针脚本已入库:`vime/scripts/debug/`。

---

## 0. 一句话现状

CP8→CP16 在**相同短样本**(~10K）上 abs_diff 从 0.0236 抬到 0.098(4.1×；长样本 0.038→0.149 同约 3.9×，
**恒定乘子**)。局部探针验证了 GDN 单卡头切分位精确、ring 仿真误差亚线性及 CPU 布局契约，
但未覆盖生产环境完整的 16-rank HCCL 通信，不能据此排除整条 CP 路径；根因尚未闭合。

## 1. 问题定义

- 指标:`train_rollout_logprob_abs_diff` = 训练侧重算 logprob 与推理引擎 logprob 的逐 token 平均 |差|。
  0.02-0.04 健康;~0.1 偏噪;≥0.4 事故。
- 业务含义:abs_diff ≈ 0.1 → 重要性采样权重逐 token 偏差 ~e^0.1 ≈ ±10%,梯度方差放大。
- 背景：模型 Qwen3.6-35B-A3B(40 层 = 30 GDN + 10 全注意力，间隔 4;GDN 16 k-head/32 v-head,
  head_dim 128;全注意力 16 q-head + 2 kv-head GQA)。训练栈 vime+Megatron+MindSpeed,
  引擎 vllm-ascend(TP2/引擎）。400K 上下文需要 CP16(TP1 PP2 CP16 EP16，双机 32 卡)。

## 2. 证据矩阵（全部实测 run)

| run | 配置 | 样本长 | abs_diff | 节点 |
|---|---|---|---|---|
| 20260920-150551 | TP1 **CP8** YaRN | ~10K | **0.0236** | 单机 |
| 212601 | TP1 PP2 **CP8** EP8 YaRN | 240K | **0.038** | 单机 |
| 093925 | TP1 PP4 **CP8** EP16 YaRN | ~230K | **0.023** | 双机 |
| 103605 | TP1 PP2 **CP16** EP16 ring | ~10K | **0.098** | 双机 |
| 114803 | TP1 PP2 **CP16** EP16 ring(当前在跑基线) | 未核 | **0.154**(step0) | 双机 |
| 112417 | TP1 PP2 **CP16** "kvallgather" | ~9K | 0.0905 ⚠️作废，见 §3.4 | 双机 |
| 143134 | TP1 **CP16** EP16 | 360K | **0.149** | 单机 |

判读:
- CP8 在单机/双机、PP2/PP4、EP8/EP16、短/长样本**全部干净** → 非 CP 因素都已控制。
- CP16 在单机/双机、短/长样本**全部异常** → 变量只剩 CP16 本身。
- 恒定 4× 乘子（36 倍长度范围内）→ 阈值型机制，不是随跳数/位置的平滑累积。

日志位置:`/mnt/pipeline-data/train_log/train_qwen36_polar_<date>-<time>.log`。
读法:`grep -oE "train_rollout_logprob_abs_diff': [0-9.]+" <log>`(mind:只打 step0 起每步一个点)。

## 3. 已排除项（不要再重做)

### 3.1 移植代码对比(vime vs slime_zxp vs verl)
- `cp_utils.slice_with_cp`(zigzag 切分)、`gdn_cp_utils.py`(**逐字节一致**)、
  `hf_attention` CP 逻辑、`qwen3_5._forward_cp`(a2a split_sections/conv/kernel 调用）、
  logprob 偏移 `get_logits_and_tokens_offset_with_cp` —— 全部一致。
- vime 与 slime 唯一结构差异:`data.py` 里 vime 直驱 Megatron core，预置 ring 三元组
  (`cu_seqlens_q = ring_cu = (cu_gdn//cp)[1:]` 无前导 0、`q_index/kv_index`、
  `cu_seqlens_*_padded` = 原始 padded 累计含前导 0);slime 靠 MindSpeed `gpt_forward_wrapper`
  内部重建。已与 MindSpeed wrapper 行为逐项核对等价。
- verl:Megatron 侧同 zigzag ring;GDN 走 HF/fla 的 contiguous+状态传递（设计不同，无对照差异)。

### 3.2 CP16 布局契约(CPU 实证 PASS)
`scripts/debug/test_cp16_layout_equiv_vime.py`:zigzag 散点、ulysses a2a+undo_thd、
gather_dup un-zigzag 三路在 cp=16 两两一致且都还原自然序（含奇数长、32-token 极短序列)。
跑法:`python3 scripts/debug/test_cp16_layout_equiv_vime.py`（纯 CPU)。

### 3.3 GDN 头切分 = 逐位精确（真 kernel 实锤）
`scripts/debug/test_gdn_head_split.py`：真实生产算子(`fla_npu_transformer` AscendC,
**不是** MindSpeed 目录下的 triton 参考实现）下，全头（32) vs 2/4/8/16 路头切分输出
**bitexact=True 全档成立**。旁证（代码审计）:grid 逐头、块尺寸与头数无关、cumsum 逐
chunk、l2norm 逐行、conv1d 逐通道、a2a 纯数据搬运。
**→ 仅证明单卡 GDN kernel 的头切分等价，不证明真实 CP16 通信与端到端 GDN 输出等价。**

2026-09-28 代码复核：将六段 CP→HP all-to-all 按目标 rank 合并打包，
CPU 模拟下 CP8/16、batch 1/2、FP32/BF16 的输出、重排和输入梯度与原实现逐位一致。
这是候选通信优化，尚无真实 HCCL 对照证据，不能标记为 CP16 一致性修复。
构造参数另缺少 key heads 对 TP×CP 的整除检查；TP1×CP16 满足约束，该缺口不解释本例。

### 3.4 kvallgather 早期证据作废
- 本版 MindSpeed 的 kvallgather-THD 路径(`AttnFuncWithCPAndKVAllGatherForTHD`）假设
  **contiguous 分片**:`get_cu_seqlens_qkv_before_attn` 按 `cu[-1]//cp` 给每 rank 算单个
  连续窗口；all-gather 后按 rank 序拼接当自然序，无 zigzag 重排（SBHD 变体才有 reorder)。
- vime 数据是 zigzag → 该路径对 vime 不可能按预期生效；112417 的 0.0905 只是单步+
  样本更短的噪声。**"kvallgather 只修 7.6% → GDN 占 90%"的归因已撤回。**
- 若未来要用真 kvallgather：需给 MindSpeed THD 路径补 zigzag reorder（参照同文件
  `get_seq_chunk_ids_for_reordering_before_attn` 的 SBHD 版），工作量集中在
  `MindSpeed/.../kvallgather_context_parallel.py` 的边界/重排数学。

### 3.5 ring 结构税亚线性（两种独立仿真）
- 理想化 CPU 仿真（`scripts/debug/sim_ring_rescale_error.py`):cp8→cp16 = 1.24×。
- 单卡真实 kernel 复刻(`scripts/debug/sim_ring_real_kernel.py`)：按 ring_context_parallel
  真实调度逐跳调 `npu_fusion_attention`（同 sparse_mode、bf16 逐跳合并；**合并统计必须自算
  精确 fp32,kernel 返回的 softmax_max/sum 是内部规约约定、与朴素行 max/sum 定义不符**),
  cp2→4→8→16 = 1.0→1.67→2.36→3.27×,**cp8→cp16 仅 1.38×**；重尾分布下 1.34×。
- **→ ring 结构上给不出 4×。**

### 3.6 其他已排除
packed 权重同步（当时未开）、thinking 插件、权重腐败（引擎侧一致性校验 PASSED)、
训练漂移（step0 即存在）、TP2+SP 老机制（异常 run 是 TP1)、EP 大小（093925 EP16 干净）、
PP 深度（PP2/PP4 都有干净 CP8)、双机拓扑（093925 双机 CP8 干净）、rope/YaRN(240K 实测一致)、
`use_fused_ring_attention_update`（未开，合并走 forward_update_without_fused 已计入仿真）。

## 4. 剩余嫌疑（按优先级）与下一步

### 4.1【最高优先】per-position |diff| 剖面 —— 真机一次 run 定方向
埋点已就绪:`VIME_SAVE_TIS_LOGPROBS=<目录>`(actor 环境白名单已含,直接 export 后起训即可;
`loss.py:1067` → `validation_evidence.py`,每个 step×microbatch×rank 存一个
`tis_evidence_step{S}_mb{I}_rank{R}.pt`，含 per-token 的 train/rollout logprobs、token 位置、
token sha256、cp_rank 等,只在 TP0+last-PP rank 存)。

做法:
1. CP16 run 开埋点跑 1-2 步（当前基线配置即可，短样本即可复现 0.098);
2. 汇总所有 rank 的 .pt，把 |train_lp − rollout_lp| 按 token 在序列内的**位置**分桶画曲线；
3. 判读:
   - **2cp 块界（每 ~313 token,10K/32）尖峰** → 索引/布局类 bug(尽管布局已 CPU 验证,
     真机上还有 rope/ring 索引交互的可能）;
   - **随位置平滑增长** → 递归/状态累积（但 GDN 已位精确排除，若出现则指向别处）;
   - **均匀噪声** → 纯舍入，说明 4× 另有系统性来源（见 4.3)。
4. 对照：同数据 CP8 一份（可选，用于差分）。

### 4.2 logprob 对齐管线执行级验证（纯 CPU，半小时）
`slice_log_prob_with_cp` + `all_gather_with_cp` 在 cp=16 的端到端配对正确性：
构造已知函数的假 logprob，过一遍切分→all-gather→拼接，验证逐 token 对齐。
代码已审（与 slime 一致），缺执行级确认。入口:`vime/backends/megatron_utils/cp_utils.py`。

### 4.3 era 间未控变量核查（零成本）
CP8 的 0.0236 来自 9/20 单机 run,CP16 的 0.098 来自 9/23 双机 run。虽 093925（双机 CP8）
干净，仍可补一个**当前双机 + CP8 + 短样本**对照（PP4 CP8 EP16，即 093925 配置缩短样本），
彻底排除"双机 era 系统面"。注意 093925 用的 PP4；若复现用 PP2 CP8 → DP=2，也在控制范围内。

### 4.4 真机数据分布效应（探针可覆盖）
探针 B(`sim_ring_real_kernel.py`）用的是 randn/人工重尾；真实隐状态的注意力分数分布
更极端。可用真实模型某层的 q/k/v dump 喂探针 B 复测 cp 缩放。

## 5. 环境/操作坑（省时间）

1. **单卡跑 GDN/FA 探针的环境**（缺一不可，否则报 `aclnnRecomputeWUFwd not in libopapi.so`):
   ```bash
   ASCEND_RT_VISIBLE_DEVICES=<空闲卡> \
   ASCEND_CUSTOM_OPP_PATH=/usr/local/Ascend/cann-9.0.0/opp/vendors/fla_npu_transformer \
   LD_LIBRARY_PATH=/usr/local/Ascend/cann-9.0.0/opp/vendors/fla_npu_transformer/op_api/lib:$LD_LIBRARY_PATH \
   python3 scripts/debug/test_gdn_head_split.py
   ```
   （探针需要 fla_npu 厂商算子包;`/tmp` 原版可能已不在，以 `scripts/debug/` 为准。)
2. **npu_fusion_attention 的 sparse_mode**:2=带 triu mask 的因果(**必须传 mask,否则不遮**);
   3=右下对齐（Q/KV 不等长时注意）;0=全可见；sparse=0 且 pre_tockens>2048 会 ACL 报错。
3. **MindSpeed 参数不进 args dump 也不回显**:`context_parallel_algo`、`QWEN36_CP_MODE` 等
   要从运行中进程验证:`tr '\0' ' ' < /proc/$(pgrep -f train.py|head -1)/cmdline | grep -oE "context-parallel-algo [a-z_]+"`。
4. **Ray actor 不继承父进程 env**：诊断变量须在白名单(`VIME_SAVE_TIS_LOGPROBS/VIME_MEM_PROBE/
   VIME_EMPTY_CACHE_PER_STEP` 已在 `vime/ray/actor_group.py`)或走 `--train-env-vars` JSON
   （注意 argparse last-wins，多次传会覆盖，脚本里已做合并注入）。
5. **训练任务由用户自己启动**(别代跑占卡 run)；单卡小探针（<1 分钟、<1G）挑空间卡可接受。
6. 当前在跑的 run:20260923-114803(CP16 ring 基线，无 kvallgather 标志)。
   **注意:它的 step0 abs_diff=0.154,比 103605 的 0.098 更高** —— 同配置 run 间存在
   ~1.5× 的摆动(疑似样本长度/内容构成差异,日志未直接打样本长度),解读新数据前先核对
   样本长度分布,别把摆动当回归。

## 6. 关键文件索引

| 内容 | 位置 |
|---|---|
| 调查主文档 | `vime/docs/design/train_inference_consistency_abs_diff.md` |
| 本交接文档 | `vime/docs/design/cp16_absdiff_handoff.md` |
| 探针:CP16 布局等价(CPU) | `vime/scripts/debug/test_cp16_layout_equiv_vime.py` |
| 探针:GDN 头切分位精确(单卡) | `vime/scripts/debug/test_gdn_head_split.py` |
| 探针:ring 真 kernel 复刻(单卡) | `vime/scripts/debug/sim_ring_real_kernel.py` |
| 探针:ring 理想化仿真(CPU) | `vime/scripts/debug/sim_ring_rescale_error.py` |
| CP 切分 | `vime/vime/backends/megatron_utils/cp_utils.py:299` |
| data.py 的 CP 打包与 ring 三元组 | `vime/vime/backends/megatron_utils/data.py:97-153` |
| GDN CP 路径 | `vime/vime_plugins/models/qwen3_5.py`(_forward_cp) |
| ring 驱动 | `MindSpeed/.../ring_context_parallel/ring_context_parallel.py:922 forward` |
| kvallgather-THD(contiguous-only) | `MindSpeed/.../dot_product_attention/kvallgather_context_parallel.py:395` |
| per-token 埋点 | `vime/vime/backends/megatron_utils/validation_evidence.py`(loss.py:1067 触发) |
| 指标计算 | `vime/vime/backends/megatron_utils/loss.py`(abs_diff ~1063) |

## 7. 建议的结案标准

- per-position 剖面定性（三种形态之一）→ 锁定层类型/位置;
- 若剖面指向 ring:修 kvallgather-THD 的 zigzag 兼容（§3.4）替代 ring，验证 CP16@10K → ~0.03;
- 若剖面均匀：转头查 era 系统面(§4.3）与指标管线(§4.2);
- 最终验收:CP16 短样本 abs_diff ≤ 0.035 且 360K 长样本 ≤ 0.05。
