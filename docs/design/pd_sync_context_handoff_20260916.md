# PD 分离同步训推:全新 session 交接上下文(2026-09-16)

本文给全新接手 session：读完即可继续，不要重复试错。深度证据链见 `pd_sleep_wake_kv_fix_design_20260912.md`、`pd_sync_debug_handoff_20260910.md`、`pd_sync_precision_handoff_20260911.md`。

## 0. 环境与代码版图

- **硬件**：单机 16 张 Ascend 910B2C(80.48.5.52,0-7 / 8-15 两个 HCCS 域，跨域 RoCE);Polar 已挪到 80.48.5.66。
- **代码仓**:
  - `/workspace/vime`(a3-pd 分支，**主工作分支**,PD 内容已落主线）;
  - `/workspace/vime-dev-pd-sync`(dev/pd-sync，调试档案分支：全部探针/diag/调试文档，不动）;
  - `/workspace/vllm-ascend-023`(pr-11976，引擎修复，editable install，引擎读磁盘当前码）;
  - `/workspace/vllm-023`(releases/v0.23.0);Polar 在宿主 `/home/c00937190/polar`（主仓）+ `/home/c00937190/polar-sync-rollout`(worktree)。
  - 引擎侧全部 PD 改动的 patch 存档：`/workspace/vime/docs/design/patches/vllm_ascend_023_pd_sync_20260913.patch`。

## 1. 已完成且验证过的工作

### 1.1 两个根因已修（全部 E2E 验证)

- **根因 A(GDN remote recompute 分诊链断）**:PD+nomtp+编译下 recompute 被错分为 1-token prefill 走错 kernel → 乱码。修复 = vime per-group additional_config 下发修正（`ca561b2b`)+ gdn split import 换 ascend 带钩子版（vllm-ascend `6afe81ba`)。验证：编译全开、nomtp、direct==PD 逐 token 一致。
- **根因 B(level-2 sleep 后 Mooncake 投零/投旧页）**：最终定因——**连接活跃时 ADXL `DeregisterMem` 返回 PARAM_INVALID 被 Mooncake `(void)` 吞掉**，解注册从未生效 → NIC 的 VA→PA 绑定永远陈旧。修复 = **sleep 时注销、wake 时重注册**（要求 sleep 时无活跃连接：`ASCEND_USE_SHORT_CONNECTION=1`,vllm-ascend `1bcb4a4b`,env `VIME_PD_KV_REREGISTER_ON_WAKE=1`)。验证：裸 ADXL 探针双侧全通（`tools/adxl_raw_remap_probe.cc`)+ E2E 两轮 sleep/wake 字节级一致。旧的 8G 常驻 workaround(`VIME_KV_SLEEP_PERSISTENT`)已废弃，与本修复互斥。
- 被排除的路线：同 VA 任何刷新（探针证伪）、fresh-VA+重捕获（打破 vLLM sleep 的 VA 稳定不变式，重捕获栈连续踩坑，git 历史留档）、别名 VA(ADXL 不支持别名传输）。

### 1.2 rebase 到 a3-pd 主线（完成并 E2E 通过)

a3-pd 顶端 9 个 commit(`90ab4387..5e2f4d09`)：两个修复 + 文档/patch 存档 + proxy 合并（指标聚合+revalidate 端点）+ PD 启动脚本/12卡YAML + post-wake 探针最小形态（`VIME_PD_POST_WAKE_PROBE=1` 门控）。单测全过；E2E(pd_rebase_verify2）两轮 rollout+两次权重更新+两次 sleep/wake 全过。探针体系留在 dev/pd-sync 不回迁。

### 1.3 Polar 问题链（已全部趟平）

- **公司代理劫持**:vime/polar 间 HTTP/SSE 必须 `NO_PROXY` 含 80.48.5.52 和 80.48.5.66，否则长连接卡死（我探针的"超时/504"都是假象）;
- **polar startup_check 卡死**：重启脚本里的 inference startup_check 引擎不在线时必 502，且把 gateway 留死（paused+epoch-enforced)。已在 `/home/c00937190/polar/deploy/ascend_operator/restart_polar_host.sh` 打默认跳过补丁（`POLAR_RUN_STARTUP_CHECK=1` 才跑）;
- **版本不匹配**:polar 新代码的 epoch-enforcement 与 vime 裸 admin 调用不兼容 → 幽灵 session 409/404 死循环。解法：polar 用 `mine/dev/sync-rollout` 分支（无 enforcement)+ 本机 profile。

### 1.4 工具

- `tools/rollout_perf_sampler.py`：性能采样器（每 5s 抓引擎吞吐+polar observer 状态写 JSONL，只读无侵入，已提交 a3-pd)。

## 2. 当前部署状态

- **Polar**:`80.48.5.66:8180`(rollout)/`:8200`(gateway),health OK;observer `http://80.48.5.66:18189`。
- **训练机**(.52):vLLM LB proxy 在 `8001`（引擎起来时才有）。
- **残留注意**:.52 的 8180/8200 上可能还有**僵尸 polar 实例**(ghost-loop)，建议杀（`ss -tlnp | grep -E ':8180|:8200'` → kill)。
- **vime(a3-pd）当前工作区**（部分未提交）:
  - PD 脚本：`start_sync_pd_single52.sh`(polar 默认 66:8180、no_proxy 内置、ulimit 65536 在 run-qwen36-35b-polar-multi-pd.sh 的 ray start 前）;
  - 布局：rollout 16 卡全共卡（0-15 share actor),`ROLLOUT_NUM_GPUS=16`;
  - PD yaml(`vllm_qwen36_35b_polar_dual140_pd_12card.yaml`)：拓扑 **2P6D**(prefill 2×TP2 卡0-3 + decode 6×TP2 卡4-15),`enable_flashcomm1: false`(P/D 全关，EP 不用开）,prefix_caching=1;
  - batch 默认 8/8/64;`VLLM_GPU_MEM_UTIL=0.70`(PD 侧只能 0.70,0.80 启动权重同步必 OOM——非 PD 可用 0.80)。

## 3. 当前卡点（接手第一件事)

**polar(.66）的推理路由指错了**：重启后 observer 显示 gateway 推理上游 `ConnectError: All connection attempts failed`，导致所有 session 提交 504、run 全拒。polar profile 的 `sglang_router_url` 必须指到 **`http://80.48.5.52:8001`**（训练机 LB proxy，引擎启动后才有）。修 polar profile 并重启 polar 后即可重拉。

## 4. 启动命令速查

### PD 分离（当前形态：16卡 2P6D、prefix cache on、flashcomm 全关、mem_util 0.70)

```bash
cd /workspace/vime
VIME_PD_KV_REREGISTER_ON_WAKE=1 ASCEND_USE_SHORT_CONNECTION=1 VIME_PD_POST_WAKE_PROBE=1 \
NUM_ROLLOUT=2 RUN_ID=<名字> \
bash scripts/start_sync_pd_single52.sh
```
(polar 地址/no_proxy/ulimit 已内置脚本，不用带）

### 非 PD 基线（共卡）

```bash
cd /workspace/vime
bash scripts/start_sync_homo_single52.sh
```

### 性能采样器（换 run 换文件名区分）

```bash
cd /workspace/vime
nohup python3 tools/rollout_perf_sampler.py --out /home/docker/logs/perf_<标签>_$(date +%m%d_%H%M%S).jsonl --interval 5 > /tmp/perf_sampler.log 2>&1 &
```

### Polar 重启（宿主机）

```bash
cd /home/c00937190/polar-sync-rollout
POLAR_PROFILE=deploy/ascend_operator/profile.t2a.yaml POLAR_RUN_ID=polar_$(date +%Y%m%d_%H%M%S) \
NO_PROXY=127.0.0.1,localhost,80.48.5.52,80.48.5.66 no_proxy=127.0.0.1,localhost,80.48.5.52,80.48.5.66 \
bash deploy/ascend_operator/restart_polar_host.sh
```

## 5. 规划（性能调优，进行中的目标)

1. **修好 polar 路由（§3)→ 完整跑通一把 PD 训推并采吞吐**;
2. **基线对比**:PD vs 非 PD，对齐口径：batch 8/8/64、prefix cache 同开、同一 polar、同 12/16 卡；注意 mem_util 不可比（PD 上限 0.70 vs 非 PD 0.80，但 KV 峰值才 11%，不影响吞吐口径）;
3. 待验证的新变量：**2P6D 拓扑**(decode 6 引擎）和 **PD 侧 prefix cache 开启**——首跑重点盯 startup probe 与输出精度；
4. 消短连接开销：Mooncake 补丁暴露 `disconnect_all`（变体 P)，可去掉 `ASCEND_USE_SHORT_CONNECTION` 的每次建链 ~15ms;
5. 上游 issue 素材（Mooncake 吞 `DeregisterMem` 错误 + ADXL 连接 pin 语义）：裸探针 `tools/adxl_raw_remap_probe.cc` + `tools/build_adxl_raw_remap_probe.sh` 可复现。

## 6. 操作纪律（血泪换来的）

1. 所有动作/代码/上机先汇报，用户允许再动（第一原则）;
2. 改代码/启动前核对"日志↔run↔代码版本"是否同一套（陈旧 Ray 集群会复用旧代码）;
3. vime/polar/引擎之间任何 HTTP 探针必须 no_proxy 直连，过代理全假像；
4. polar 真实错误只看 polar 侧日志/gateway.log,vime 侧只有压扁后的二手信息；
5. 每次 run 前清场:`ray stop --force` + pkill vllm 残留 + npu-smi 确认；
6. 日志位置：训练 `/mnt/pipeline-data/train_log/train_<runid>.log`，启动器 `/home/docker/logs/`。
