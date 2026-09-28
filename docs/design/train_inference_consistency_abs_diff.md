# 训推一致性(abs_diff)问题:调查、根因与解决方案

> 范围:qwen3.6-35B-A3B MoE 模型在 vime + Megatron(训练侧)与 vllm-ascend(推理侧)之间的
> logprob 一致性(train-inference / TIS)。记录 2026-08~09 的完整调查、证据链、根因分解
> 与配置决策,供后续排查与配置变更参考。
> 状态:CP8 定案配置已验证(0.023);CP16 抬升 4× 根因调查中——局部数学探针通过，真实 CP16 通信和端到端路径尚未排除。
> (GDN 头切分位精确 / ring 亚线性 1.38× / 布局契约 CPU 验证 / 移植代码与 slime_zxp 一致);
> kvallgather 早期证据因布局不兼容作废;剩余嫌疑收敛到系统面(指标管线执行、era 间未控变量),
> 下一步 per-position |diff| 剖面定位。

---

## 1. 问题定义与指标判读

RL 流程:推理引擎生成样本并记录每个 token 的 logprob,训练侧重算同一批 token 的 logprob 做
重要性采样(TIS)。两侧**理论上是同一个模型**,但跑在两套不同引擎上,数值实现不同。

### 1.1 指标与读法

| 指标 | 定义(loss.py) | 回答的问题 | 健康判读 |
|---|---|---|---|
| `train_rollout_logprob_abs_diff` | `mean(|train_lp − rollout_lp|)`,逐 token | **逐 token 数值差有多大(一致性本体)** | 0.02-0.04 健康;~0.1 偏噪;≥0.4 事故 |
| `train/tis` | `mean(exp(old_lp − rollout_lp))` | 比率分布**中心**——有没有系统性偏向 | ≈1.0 为无偏(不代表一致!) |
| `train/tis_abs` | `mean(|exp(old_lp−rollout_lp) − 1|)` | 平均每 token 权重误差 | ≤0.04 健康;~0.1 偏噪;≥0.4 事故 |
| `tis_clipfrac` | 越界被裁剪的 token 比例 | TIS 机制兜不兜得住 | <1% 可接受 |

**关键判读**:`train/tis ≈ 1` **不等于**一致——它只说明差值正负抵消(中心正),逐 token 抖动要看
`abs_diff`/`tis_abs`。TIS 机制只截尾部(clip),主体偏移原样进入重要性权重 → abs_diff 是"主体税"
的直接度量。

### 1.2 为什么关心

每 token 的 |log-ratio| ≈ abs_diff → 重要性权重逐 token 平均偏差 ≈ e^abs_diff。0.03 → ±3%
(可忽略);0.15 → ±16%(梯度方差显著放大,有效样本打折扣)。

---

## 2. 证据链(按时间)

### 2.1 全量 35 run 的两簇(2026-09-20)

对全部带 abs_diff 的历史 run 做配置+模式+数值对照:

```
TP=1 + SP=False (16 个 run): abs_diff = 0.024 ~ 0.037   ← 健康簇
TP=2 + SP=True  (15 个 run): abs_diff = 0.065 ~ 0.19    ← 异常簇
```

与同步/异步、CP(1/8)、EP(8/16)、rope/YaRN、thinking 插件、packed 开关**全部无关**。
"异步时 TIS 正常"不成立:polar_pd 系列(8/3-14)无此埋点;异步 TP2 同样 0.15-0.19,
只是被权重滞后语义掩盖。

### 2.2 长度依赖与 0811 反例澄清

- 0811(TP2+SP, 平均回复 23K)= 0.031 ← 曾误以为"干净 TP2",实为**短回复时代**;
- 0817(TP2+SP, 45-72K)= 0.152;9/18(TP2+SP, 215-227K)= 0.165。
- 统一模型:**abs_diff ≈ TP/SP 数值放大系数 × 序列长度**(TP1 系数极小,TP2+SP ~5 倍)。

### 2.3 CP8→16 的引入与决定性对照(2026-09-22 ~ 09-23)

| run | 配置 | 样本长 | abs_diff |
|---|---|---|---|
| 212601 | TP1 PP2 **CP8** EP8 YaRN | 240K | **0.038** ✅ |
| 143134 | TP1 PP2 **CP16** EP16 YaRN | 360K | **0.149** ❌ |
| 093925 | TP1 PP4 **CP8** EP8 YaRN(双机) | ~230K | **0.023** ✅ |
| 103605 | CP16 **ring**(短样本) | ~10K | 0.098 |
| 112417 | CP16 **kvallgather**(短样本) | ~9K | 0.0905 ⚠️见下 |

两条硬结论:
- **CP 结构是主因,不是长度**:CP16@10K(0.098)已是 CP8@240K(0.038)的 **2.5 倍**;
  且 CP8@10K=0.0236(20260920-150551,TP1)与 CP16@10K=0.098 同为短样本 → **CP8→CP16 抬升 4.1 倍**。

⚠️ **kvallgather 行证据作废(2026-09-23 复查)**:
- 只跑了 step 0 一步,且样本构成不同(~9K vs ~10K),0.0905 vs 0.098 的差可用长度差解释;
- 更根本的:本版 MindSpeed 的 kvallgather **THD 路径假设 contiguous 分片**
  (`kvallgather_context_parallel.py: get_cu_seqlens_qkv_before_attn` 按 `total//cp` 单窗口切,
  all-gather 按 rank 序直接拼接、无 zigzag 重排;SBHD 版才有 reorder)。vime 的数据是 zigzag
  (`slice_with_cp`),喂进去若真执行应当 161001/大面积垃圾——实测没崩也没变好 →
  **该路径对我们的全注意力层很可能没有按预期生效**。verl 侧注释印证了这一契约分界
  (`verl/models/mcore/util.py`: "contiguous is required by attention variants whose CP kernels
  address rows through one rank-local global_start")。
- 因此"kvallgather 只修 7.6% → ring 只占 8%"的归因**撤回**;ring vs GDN 的贡献比重新开放。

---

## 3. 根因分解(代码级)

### 3.1 已确凿排除

- packed 权重同步(当时是 `vllm_weight_sync_packed=False`);
- thinking budget 插件(无插件 run 同量级);
- 权重同步腐败(16 引擎 fused_moe 共享专家一致性校验 PASSED);
- 训练漂移(abs_diff 在 rollout 0 step 0、权重刚同步时就存在 → 纯数值);
- TP2+SP 老机制(异常 run 是 TP1);
- EP 大小(路由/专家 GEMM 数值与 EP 无关);
- 节点版本(两节点 CANN/vllm 一致:cann-9.0.0 / vllm 0.23.0);
- **代码 bug**:CP 切分(`slice_with_cp` 补到 2×CP 整除)、rope zigzag 位置
  (`_get_thd_freqs_on_this_cp_rank` 两段 offset 均正确)、YaRN(240K 实测一致)、
  GDN CP 分支(整除/切分全对)——**逐行查证全部实现正确,无 bug 可修**。

### 3.2 候选机制与量级证据(2026-09-23 实证更新)

**数据形态新观察**:CP16/CP8 的 abs_diff 比值在 36 倍长度范围内几乎恒定——
短样本 0.098/0.0236 ≈ 4.1×,长样本 0.149/0.038 ≈ 3.9×。
**恒定 ~4× 乘子 + CP8 处几乎零超额(0.0236 ≈ CP1 的 0.024)→ 这是 8→16 之间的
阈值型/离散机制,不是随跳数平滑累积的效应。**

1. **ring 在线 softmax rescale 链 —— 两次独立仿真均排除为主因**
   - 理想化 CPU 仿真(逐块精确部分 + bf16 逐跳合并):cp8→cp16 误差仅 1.24×(亚线性,
     随机舍入相互抵消);
   - **单卡真实 kernel 复刻**(/tmp/sim_ring_real_kernel.py):在一张 NPU 上按
     ring_context_parallel 的真实调度逐跳调 npu_fusion_attention(同 sparse_mode;
     合并统计改用自算精确 fp32,kernel 返回的 softmax_max/sum 是内部规约约定、
     与朴素定义不符,直接使用会污染合并):**cp2→4→8→16 = 1.0→1.67→2.36→3.27×,
     cp8→cp16 仅 1.38×;重尾分布(模拟 massive activations + sink)下 1.34×**。
     结论:ring 结构税亚线性,解释不了 4×。
   - 旁证:`use_fused_ring_attention_update` 未开,生产合并走
     `forward_update_without_fused`,每跳输出落 bf16 —— 已计入上述仿真。

2. **GDN ulysses(30/40 层)—— 单卡真 kernel 实证:头切分逐位一致(2026-09-23)**
   - 生产 GDN 走的是 `fla_npu_transformer` 厂商算子包
     (`ASCEND_CUSTOM_OPP_PATH=/usr/local/Ascend/cann-9.0.0/opp/vendors/fla_npu_transformer`;
     `mindspeed.ops.chunk_gated_delta_rule` 内部调 `torch.ops.npu.npu_recompute_w_u_fwd` /
     `npu_chunk_gated_delta_rule_fwd_h` 等编译 AscendC 算子,**不是**同目录下的 triton 参考实现);
   - **单卡实证**(/tmp/test_gdn_head_split.py,真实生产算子,T=8192,GQA 32 v-head):
     全头(32)单发 vs 2/4/8/16 路头切分分别发射,输出 **bitexact=True 全档成立**;
   - 代码审计旁证:grid 逐头、块尺寸与头数无关、cumsum 逐 chunk、l2norm 逐行、
     conv1d 逐通道、a2a 纯数据搬运;
   - **结论:单卡 kernel 的头切分输出逐位一致；不覆盖真实 16-rank HCCL all-to-all，不能排除完整 GDN-CP 路径。**

3. **GDN 递归状态差随位置累积(放大器,训推 kernel 不同源)**
   训练侧 MindSpeed triton `chunk_gated_delta_rule` vs 引擎侧 vllm-ascend 实现,
   递归状态沿位置累积 —— 这是 CP 无关的 floor 成分,但会被上游任何扰动放大。

**仍待解释的核心矛盾**:以上每一环单独验证都"精确/亚线性",但生产 CP16 恒定 4×。
剩余未隔离的系统性来源:真实数据分布下(重尾注意力分数)多跳合并的极端值行为、
或某个只在真机 16 路拓扑+真实 packing 下出现的路径。**下一步用 per-position
|diff| 剖面(VIME_SAVE_TIS_LOGPROBS)在真机上直接定位误差的位置形态:**
平滑随位置增长=递归累积;块界(2cp 边界)尖峰=索引/布局 bug;均匀=舍入噪声。

### 3.3 当前判断

**所有可隔离组件均被实证排除**:GDN 位精确(真 kernel)、ring 结构税亚线性(真 kernel
复刻 + 理想仿真双重印证)、布局/rope/logprob 对齐 CPU 实证一致、移植代码与 slime_zxp
逐点一致。但生产 CP16 恒定 4×(短长样本同比值)。矛盾指向**未被隔离覆盖的系统面**:
真实数据分布与 packing 下的端到端行为、指标/比较管线在 CP16 下的执行细节、
或 era 间未被控制的变量(数据/引擎状态)。CP 前向数学本身已无罪。

---

## 4. 解决方案与配置决策

### 4.1 定案配置(已验证有效)

**TP1 PP4 CP8 EP16(双机 32 卡)** —— 实测 abs_diff **0.023**:

- 阶段按节点切:pp0/pp1 在 .56,pp2/pp3 在 .57(跨机只有 PP p2p 小流量);
- CP8 组回**单 HCCS 域**(0-7 或 8-15),跨域通信最少;
- rescale 链回到 8 跳,数值结构 = 212601 同款(0.038 档);
- 显存:与 CP16 持平(权重 -1G,激活同预算,优化器同)——**323K 上下文内双赢**;
- DP=1,world=32,TP1 → 一致性基线(TP1 簇)。

### 4.2 kvallgather(全注意力修复,⚠️ 当前与 vime 数据布局不兼容)

`--context-parallel-algo kvallgather_cp_algo`:

- 原理:全注意力层从 ring(逐跳 rescale)改为 **all-gather 全量 KV + 单遍注意力**
  (`get_ring_degree()`: megatron=cp_size vs kvallgather=1),数值与引擎同构;
- **⚠️ 布局不兼容(2026-09-23 代码实证)**:本版 MindSpeed 的 THD kvallgather
  (`AttnFuncWithCPAndKVAllGatherForTHD`)假设 **contiguous 分片**——
  `get_cu_seqlens_qkv_before_attn` 按 `cu_seqlens[-1]//cp` 给每 rank 算单个连续窗口,
  all-gather 后按 rank 序直接拼接当作自然序。vime/slime 的数据是 zigzag 分片
  (`slice_with_cp`),两者不兼容:喂 zigzag 数据该路径要么崩要么算错。
  SBHD 变体有 zigzag reorder(`get_seq_chunk_ids_for_reordering_before_attn`),THD 没有。
  **在 vime 上要真用 kvallgather,需要 THD 路径补 zigzag 重排,或数据侧切 contiguous 布局
  (牵连 rope/loss 偏移,改动大)。** verl 在同一分界上有明确注释
  (`verl/models/mcore/util.py`: contiguous "required by attention variants whose CP kernels
  address rows through one rank-local global_start")。
- 代价(若修好):每层 all-gather KV 瞬时(本模型 GQA 2 KV 头:220K ~0.45G、360K ~0.74G/层/卡),
  full recompute 下逐层释放,峰值 +~1-2G;
- **边界:只影响全注意力层(10/40),不碰 GDN(30/40)**。

### 4.3 GDN 侧的等价修复(归因实验,进行中)

`QWEN36_CP_MODE=gather_dup`(代码内已有 A/B 路径,`hf_attention.py` gather_dup 分支):

- 原理:GDN 也走 **all-gather 全序列 + un-zigzag + 冗余单遍计算**,数值与引擎同构;
- 代价:16 rank 全序列冗余计算 + 全序列激活(≤323K 可承受;360-400K ~3.6G/层瞬时,紧);
- 验证方式:`--train-env-vars` 合并注入(见 §5.3),`QWEN36_CP_MODE=gather_dup` 起 run,
  abs_diff 若回 ~0.03 → GDN 主因锁死。

### 4.4 要避免的

- **TP2+SP**:本身就是 0.065-0.19 的异常簇,不要为解决 CP16 问题而回 TP2;
- 400K + CP8:单卡 token 预算被动 +27%,峰值顶穿风险大(409600 只能用 CP16 或接受其代价)。

### 4.5 400K 上下文的取舍(明确)

| 配置 | abs_diff | 400K |
|---|---|---|
| TP1 PP4 CP8(定案) | 0.023 | ❌ 塞不下 |
| TP1 PP2 CP16 ring | 0.098-0.149 | ✅ |
| TP1 PP2 CP16 + kvallgather | ~0.09 | ✅ |

400K 当前没有"既一致又能塞下"的配置 —— 要么 CP16 接受 ~0.09-0.15 的 TIS 税,
要么等 GDN gather_dup 在 400K 的显存账跑通。

---

## 5. 操作手册

### 5.1 验证配置是否生效(勿信日志 grep)

`context_parallel_algo`、`QWEN36_CP_MODE` 等 MindSpeed/插件参数**不进 args dump、命令行不回显**。
正确验证方式(读运行中进程的 cmdline):

```bash
tr '\0' ' ' < /proc/$(pgrep -f "train.py" | head -1)/cmdline | grep -oE "context-parallel-algo [a-z_]+|QWEN36_CP_MODE[^\"]*"
```

### 5.2 abs_diff / TIS 观测

```bash
grep -oE "train_rollout_logprob_abs_diff': [0-9.]+" <训练日志>      # abs_diff 全史
grep -oE "'train/tis': [0-9.]+" <训练日志>                          # 中心(偏不偏)
grep -oE "'train/tis_abs': [0-9.]+" <训练日志>                      # 权重误差
grep -oE "tis_clipfrac': [0-9.]+" <训练日志>                        # 裁剪率
```

判读:abs_diff ≤0.04 健康;~0.1 偏噪;≥0.4 事故(权重/数据真错)。tis≈1 只说明无系统偏。

### 5.3 开启 GDN gather_dup(归因实验)

`run-qwen36-35b-polar-multi-pd.sh` 已含合并注入逻辑(`--train-env-vars` 只能传一次,
已与 PYTORCH_NPU_ALLOC_CONF 合并):

```bash
QWEN36_CP_MODE=gather_dup bash scripts/start_sync_hybrid.sh
```

进程验证:`/proc/<train.py>/cmdline` 里应见 `"QWEN36_CP_MODE":"gather_dup"`。

### 5.4 双机部署要点(与本文相关的坑)

- `world_size` 须按 layout 覆盖后重算(`megatron_utils/arguments.py: validate_args`),
  否则双机 DP/数据切分错(单机为 no-op);
- `start_pd_worker.sh` 不可直接用于第二训练节点(CURRENT_IP 写死 head);第二节点用同一
  start_sync_hybrid.sh + `CURRENT_IP=<节点IP>` 覆盖;
- `.66/.57` 等节点:确认 `/etc/hosts` 有 localhost、**不要**设 `VLLM_USE_FASTOKENS`
  (除非该节点装有 fastokens ≥0.2.0)、HCCL 传输策略与 .56 一致
  (`HCCL_INTRA_ROCE_ENABLE=1`、`HCCL_INTRA_PCIE_ENABLE=0`)。

---

## 6. 遗留问题与后续

1. **GDN-CP / ring 尚未端到端排除**(2026-09-23 局部探针:头切分位精确;ring cp8→16 仅 1.34-1.38×)。
   gather_dup 的全规模实验受显存限制；仍需固定输入下的实际通信对照。
2. **per-position 剖面(下一步主判据)**:下一个 run 开 `VIME_SAVE_TIS_LOGPROBS=1`
   (`validation_evidence`),把 per-token |diff| 按位置/按块界分桶:
   平滑随位置增长=递归累积;2cp 块界尖峰=索引/布局 bug;均匀=舍入。
   对 CP16 与同数据 CP8 各采一份即可定位。
3. **logprob 对齐管线的端到端 CPU 测试**:slice_log_prob_with_cp + all_gather_with_cp
   在 cp=16 下的逐 token 配对正确性(代码已审,缺执行级确认)。
4. **kvallgather-THD × zigzag 不兼容**:要用真 kvallgather 需给 THD 路径补
   zigzag reorder(参照同文件 SBHD 版的 `get_seq_chunk_ids_for_reordering_before_attn`),
   或数据侧切 contiguous(牵连 rope/loss 偏移,改动大,不推荐)。
5. **400K 的一致性方案**:目前没有"既一致又能塞下"的配置,需要在 CP16 税、
   降 token 预算、或修 kvallgather 之间做产品级取舍。

## 附录 A:关键代码位置

| 主题 | 位置 |
|---|---|
| 指标计算 | `vime/backends/megatron_utils/loss.py:828-835`(tis/tis_abs), 1063(abs_diff) |
| CP 切分(zigzag+padding) | `vime/backends/megatron_utils/cp_utils.py:299 slice_with_cp` |
| rope zigzag 位置 | `Megatron-LM/megatron/core/models/common/embeddings/rope_utils.py:153` |
| GDN CP 分支(ulysses) | `vime_plugins/models/qwen3_5.py:354 _forward_cp` |
| GDN gather_dup 分支 | `vime_plugins/models/hf_attention.py:124-149` |
| ring_degree(megatron=CP, kvallgather=1) | `MindSpeed/.../flash_attention/reset_attention_mask/adaptor.py:643` |
| kvallgather flag | run 脚本 `PERF_ARGS += --context-parallel-algo kvallgather_cp_algo` |
| world_size 修复 | `vime/backends/megatron_utils/arguments.py: validate_args 开头` |

## 附录 B:run/证据索引

- 健康簇代表:212601(TP1 CP8 @240K = 0.038)、093925(TP1 PP4 CP8 双机 = 0.023)、
  20260920-150551(TP1 YaRN @10K = 0.0236)
- 异常簇代表:143134(CP16 @360K = 0.149)、103605(CP16 ring @10K = 0.098)、
  20260817~29 各 TP2+SP run(0.065-0.19)
- kvallgather ~~实证~~:112417(CP16 kvallgather @9K = 0.0905)——**证据作废**,见 §2.3 警告
  (kvallgather-THD 与 vime zigzag 数据布局不兼容,且单步+样本构成不同)
- 引擎权重校验:16 引擎 fused_moe shared-expert split-path validation PASSED(2026-09-22)
