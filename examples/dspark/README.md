# DSpark 在线训练：Qwen3.6 / Ascend NPU

本示例将 Qwen3.6-35B-A3B policy 与预训练 DSpark draft 放在同一节点的 8 张 NPU 上，交替进行 rollout、draft 训练和权重同步。默认冻结 policy，可选择联合训练。

**当前状态：已交付独立推理依赖补丁和无卡预检；真实 NPU 训练闭环仍待验收。** 原 `/workspace/vllm-023` 与 `/workspace/vllm-ascend-023` 保持原样。通过 `DSPARK_RUNTIME` 选择按下述固定基线准备的隔离环境；配置和 CPU 测试通过不能代替 NPU 推理、IPC/HCCL 热更新、显存/offload 或大模型 checkpoint 重分片验收。

## 隔离依赖与无卡检查

在已有 CANN、torch_npu、Ray、Megatron、MindSpeed 环境上准备 Python 源码覆盖层，不升级共享依赖、不编译内核、不启动服务：

```bash
cd /home/t00972278/vime
export DSPARK_RUNTIME=/home/t00972278/dspark-runtime
UV_BIN=/home/t00972278/dspark-runtime/bin/uv bash examples/dspark/prepare_runtime.sh
bash examples/dspark/run-qwen36-35B-A3B-dspark-colocate-npu.sh --cpu-preflight
```

`UV_BIN` 也可指向自行安装的 uv；脚本默认使用 `/usr/local/bin/python3.11` 建立继承系统依赖的 `.venv`，匹配本机 CANN 扩展 ABI。可通过 `BASE_PYTHON`、`VLLM_SOURCE`、`ASCEND_SOURCE` 覆盖路径。源仓库 HEAD 必须分别为 `ca4f1b7a595c5266f841e828622c3a59a86ece9f`、`1bcb4a4b926c1ca89d39fb6cf620d13fb8dcbb0e`，具体来源见 `runtime/manifest.json`。

准备脚本只在隔离目录应用 `runtime/*.patch`，校验交付源码 SHA256，并复制同基线的现有 Ascend 编译库及版本文件。Git clone 使用本机共享对象，源 Git 对象库必须保留；这是当前已安装环境上的源码覆盖层，不是通用离线安装包。`runtime.json` 记录来源、源码及编译库校验和；原模型、数据、共享仓库暂存区和共享 Python 包不变。再次执行会校验已有补丁，遇到不匹配修改则退出。

`--cpu-preflight` 先验证训练布局及文件，再隐藏加速卡并禁止 NPU/CUDA 初始化和 `ray.init`，检查真实推理模块、Speculators 转换及 MindSpeed 生产参数解析。它不加载大模型、不连接 Ray。启动脚本通过隔离解释器和 PYTHONPATH 选择补丁；V1 model runner 固定启用。

回归命令（不启动推理服务器）：

```bash
export PYTHONPATH=/home/t00972278/vime:/workspace/Megatron-LM:/workspace/MindSpeed
DSPARK_RUNTIME_TESTS=1 OMP_NUM_THREADS=1 VLLM_VERSION=0.23.0 \
  "$DSPARK_RUNTIME/vllm/.venv/bin/python" -m pytest \
  tests/test_dspark_inference_runtime.py -q -o addopts=''
```

完整无卡检查可执行 `DSPARK_RUNTIME=/home/t00972278/dspark-runtime bash examples/dspark/run_cpu_checks.sh`，包含配置预检、训练/同步/checkpoint 回归和推理依赖测试。

纯 CPU 数值回归通过 `tests/dspark_cpu_bootstrap/sitecustomize.py` 恢复 PyTorch CPU optimizer/checkpoint 行为，并拦截 NPU/CUDA/Ray 初始化；这些设置也传给 Gloo/checkpoint 子进程。编排单测的 NPU 存在标志是模拟值，不代表有空闲卡。真实依赖预检及推理 loader 测试使用另外的进程，不使用该模拟标志。请勿把这个测试专用 PYTHONPATH 用于实际训练。

推理测试使用真实训练导出、vLLM 参数构造和加载器，验证 TP1/TP8 分片及两轮逐参数更新；硬件 attention 使用无运算替身，并未执行 NPU attention/collective。confidence 参数会加载并同步，但现有 Ascend proposer 不使用 confidence head 控制草拟长度。支持本迁移的 Qwen3、vanilla Markov、完整词表；不包含 GPU V2/DeepSeek DSpark 或其他 Markov 变体。

有卡后启动专用 Ray head 时也须使用 `"$DSPARK_RUNTIME/vllm/.venv/bin/python" -m ray.scripts.scripts start ...`，并保留相同 `DSPARK_RUNTIME` 和 `PYTHONPATH`；仅改 driver 解释器而使用旧 Ray head 不能保证 worker 依赖一致。

## 模型和运行配置

| 项目 | 默认值 |
| --- | --- |
| Policy HF | `/home/docker/Qwen3.6-35B-A3B` |
| Policy torch_dist | `/home/docker/Qwen3.6-35B-A3B_fused_torch_dist`，初始 release |
| Draft | `/home/weight/Qwen3.6-35B-A3B-Dspark/model.safetensors`，相邻 `config.json` |
| 数据 | `/home/t00972278/dataset/dapo-math-17k/dapo-math-17k.jsonl`，`prompt` / `label` |
| 训练并行 | TP1 / PP1 / CP1 / EP8 / ETP1，BF16，raw 转换 |
| Rollout | 单引擎 TP8，vLLM eager + sleep mode |
| Draft 结构 | 5 层、hidden 2048、intermediate 6144、词表 248320 |
| Draft 位置与采集 | block 8、mask 248077、RoPE theta 10000000、decoder output 层 `1 9 19 29 36` |
| 默认小规模配置 | 2 轮；每轮 8 个 prompt × 2 个回答；GBS 8；32 anchors；每 2 轮保存 |

复用 `scripts/models/qwen3.5-35B-A3B.sh` 的 Qwen3.5/3.6 GDN/MoE 配置。policy 的 partial RoPE 与 draft 的完整 RoPE 分别配置，不使用 Qwen3-4B 的词表、层数或 mask token。训练层号按 decoder 输出从 0 开始，对应 draft 配置中的 HF 层号 `[2,10,20,30,37]`；CLI 使用空格分隔。

首次运行需要原生 torch_dist policy checkpoint，默认显式设置 `--finetune --no-load-optim --no-load-rng --start-rollout-id 0`。已有 PP8 release 已核对元数据，但实际加载到本示例布局仍需联调验证。不要将 HF 目录当作 raw 模式训练 checkpoint。

## 只读预检

先按当前环境加载 Ascend CANN、torch_npu 及相关动态库环境。脚本使用当前 checkout 的绝对路径；从任意工作目录调用均可。

```bash
cd /home/t00972278/vime
# 模型/数据/数值配置与 safetensors header 检查；不导入训练运行时或连接 Ray。
bash examples/dspark/run-qwen36-35B-A3B-dspark-colocate-npu.sh --config-only

# 打印 shell 安全转义的训练命令；只检查数值/布局，不要求模型文件存在。
bash examples/dspark/run-qwen36-35B-A3B-dspark-colocate-npu.sh --print-command

# 默认模式：配置 + 已安装 vLLM/Ascend 能力检查；依赖通过后走生产参数解析。
bash examples/dspark/run-qwen36-35B-A3B-dspark-colocate-npu.sh --preflight
```

`--print-command` 输出用于核对训练参数；正式运行请使用脚本的 `--run`，以保留 MindSpeed 注册和 Ray 环境传递。

依赖预检检查 `method=dspark`、`Qwen3DSparkForCausalLM` 注册/loader、Ascend proposer/patch 导入以及生产参数入口。它不构建推理模型；Speculators 配置转换、真实推理 TP8 loader、IPC/HCCL 会话和下一轮使用新 draft 必须在真实服务中验收。当前依赖检查失败时不会继续参数解析、连接 Ray、创建输出目录或启动训练。

## Ray 与正式运行

本示例连接**同一主机、同一 Python 环境中已启动的专用单节点 Ray head**，要求其恰好声明 8 个 NPU 资源，并与脚本使用相同的 `ASCEND_RT_VISIBLE_DEVICES`。选择已空闲、可用于本任务的卡和端口。仅修改驱动脚本的可见卡列表不会更改已经启动的 Ray head 的设备分配。

以下为准备环境后的启动示例；不要在迁移预检阶段执行：

```bash
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export RAY_EXPERIMENTAL_NOSET_ASCEND_RT_VISIBLE_DEVICES=1
export RAY_ADDRESS=127.0.0.1:16379
# NODE_IP 为本机供 Ray/HCCL 使用的可达 IPv4 地址。
NODE_IP=192.0.2.10  # 替换为本机实际 IPv4 地址
ray start --head --node-ip-address="$NODE_IP" --port=16379 \
  --num-gpus=0 --resources='{"NPU":8}' \
  --dashboard-host=127.0.0.1 --dashboard-port=18265 \
  --temp-dir=/tmp/ray-dspark-qwen36 --disable-usage-stats

cd /home/t00972278/vime
# NO_PROXY 可补充本机内网地址；不要把训练流量送到 HTTP 代理。
NO_PROXY="127.0.0.1,localhost,$NODE_IP" \
SAVE_DIR=/home/t00972278/vime/runs/dspark-qwen36-first \
bash examples/dspark/run-qwen36-35B-A3B-dspark-colocate-npu.sh --run
```

脚本在预检通过后才连接 Ray，校验节点/NPU 资源，将 checkout 的 PYTHONPATH 与指定的 Ascend/HCCL 环境通过 Ray runtime_env 传递给训练/rollout worker，再调用本 checkout 的 `train.py` 入口。它不启动或停止 Ray head，不执行 `pkill` 或清理其他任务。结束时只断开本 driver；VIME 训练入口按原流程清理本任务的 rollout manager。

默认输出目录为当前 checkout 下带 UTC 时间的 `runs/dspark-qwen36-*`；正式运行会保存 `dspark-launch.json`，记录 checkout、命令参数及指定的运行环境。需要持久控制台日志时可使用 `set -o pipefail` 并将 `--run` 输出通过 `tee` 保存。默认保存周期会写完整 policy/draft/optimizer checkpoint，需准备相应磁盘空间。

## 可调环境变量与恢复

| 变量 | 默认值 / 含义 |
| --- | --- |
| `PYTHON_BIN` | 设置 DSPARK_RUNTIME 后默认隔离 `.venv/bin/python`，否则为 `python3` |
| `DSPARK_RUNTIME` | 显式选择 prepare_runtime.sh 准备的固定基线隔离环境 |
| `MEGATRON_DIR` / `MINDSPEED_DIR` | `/workspace/Megatron-LM` / `/workspace/MindSpeed`，加入 PYTHONPATH |
| `MODEL_DIR` / `DSPARK_MODEL` | 上表的 policy HF / draft 目录 |
| `POLICY_LOAD` | 上表 policy torch_dist 根目录，仅用于首次 finetune |
| `DATA_PATH` / `SAVE_DIR` | 数据路径 / 本次输出目录 |
| `RESUME_FROM` | 默认空；完整 DSpark 训练 checkpoint 根目录，包含 iteration marker |
| `FREEZE_POLICY` | `1` 仅训练 draft；`0` 联合训练；恢复时应与 checkpoint 一致 |
| `NUM_ROLLOUT` / `SAVE_INTERVAL` | `2` / `2`；恢复时 NUM_ROLLOUT 是总目标轮数 |
| `ROLLOUT_BATCH_SIZE` / `N_SAMPLES_PER_PROMPT` / `GLOBAL_BATCH_SIZE` | `8` / `2` / `8`；每轮样本数须为 GBS 的整数倍，GBS 须为 DP8 的整数倍 |
| `ROLLOUT_MAX_PROMPT_LEN` / `ROLLOUT_MAX_RESPONSE_LEN` | `2048` / `1024`，二者之和不能超过 MAX_MODEL_LEN |
| `MAX_MODEL_LEN` / `MAX_TOKENS_PER_GPU` | `4096` / `4096`，训练与推理长度上限 / 动态批次 token 预算 |
| `DSPARK_NUM_ANCHORS` / `LR` | `32` / `1e-6` |
| `VLLM_MEMORY_UTILIZATION` / `MAX_NUM_SEQS` | `0.45` / `8`；显存适配仍需实际测量 |
| `UPDATE_WEIGHT_BUFFER_SIZE` | `268435456` 字节；单个较大参数仍可能超过桶限制 |

`HCCL_HOST_SOCKET_PORT_RANGE`、`HCCL_NPU_SOCKET_PORT_RANGE`、HCCL 超时/BUFFSIZE、`PYTORCH_NPU_ALLOC_CONF` 等也可从环境覆盖，默认值见脚本。首轮固定 8 卡 TP1/PP1/CP1/EP8、无 MTP、无 YaRN、非量化，不通过额外 CLI 参数绕过模型一致性检查。

恢复示例：

```bash
RESUME_FROM=/home/t00972278/vime/runs/dspark-qwen36-first \
SAVE_DIR=/home/t00972278/vime/runs/dspark-qwen36-resumed \
NUM_ROLLOUT=4 FREEZE_POLICY=1 \
bash examples/dspark/run-qwen36-35B-A3B-dspark-colocate-npu.sh --preflight
# 依赖和真实 checkpoint 验收完成后，同样环境改用 --run。
```

恢复模式不传 finetune/no-load-optim/no-load-rng，不回退到初始 policy；使用新的输出目录。模型、draft 配置及冻结模式须与保存时一致。preflight 只检查 checkpoint 目录结构；第 5 步实现的加载器会在实际恢复前验证完整 draft tensor 和配置。完整训练 checkpoint 包含 draft/optimizer；可选 policy HF 保存不等于可恢复的 DSpark 训练状态。

## 联调验收

依赖补齐后，先运行上述两轮小规模配置，检查：

1. 正确加载 policy 和 pretrained draft；冻结模式下 policy 不变、draft loss/梯度/参数有效。
2. policy/draft 分别同步到推理对象；两者确认完成后发布版本并恢复 rollout。不能仅凭 HTTP 成功判断 draft 已更新。
3. 两轮 offload/onload 后参数视图、优化器状态和最新 draft 数值一致，无显存持续增长或陈旧快照。
4. 生成完整 checkpoint，使用恢复示例继续训练；核对加载的 iteration、draft 参数和 optimizer 状态。

CPU 回归可运行 `tests/test_dspark_*.py`、`tests/test_npu_weight_offloader.py` 和 `tests/test_npu_training_state_offloader.py`。真实 Qwen3.6 NPU/EP8、推理依赖及 PP8 checkpoint 重分片仍属于第 7 步联调验收范围。
