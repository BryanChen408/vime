# 合并的 AscendC RL 数据集（每算子 5 个 case）

共 **2300 个任务，11500 个 case**：NPUKernelBench 43、CANN_Ops 280、DRKernel 1977。
DRKernel 名称虽含 2k，当前 `operator_tasks.ascendc.jsonl` 实际只有 1977 条；本次保留当前清单全部任务，未恢复已移出清单的文件，未额外加入旧 filtered189。

- `operator_tasks.jsonl`：训练任务。prompt 全部使用指定 NPUKernelBench JSONL 第一条的模板，只替换算子名；保留各来源 metadata。
- `op_tasks/{op}.py`、`op_tasks/{op}.json`：每算子一对文件。JSON 是 JSON Lines，恰好 5 行。
- `manifest.jsonl`：原文件路径、原/新源码 SHA256、采样索引和不同输入规格数量。
- `report.json`：转换结果与覆盖范围。
- `validation_meta.json`：1977 个 DRKernel 最终输入加载器的 meta-device 检查结果。

## 用例规则

1. NPUKernelBench 保留当前 `op_tasks` 的全部 5 个原始规格。
2. CANN_Ops 按 dtype、shape 和属性值的覆盖增益选择最多 5 个原有规格。原规格不足 5 个时复用规格、更换种子，不伪造未经验证的新形状；对显式固定数据，换种子不会改变其数据。每条记录保留 `source_case_index`。
3. DRKernel 保留原模型、初始化及输入生成计算。仅当全局 `batch_size` 不被模型、初始化、其他 helper 或派生全局变量读取时，选择不大于原 batch 的 5 个值。其他算子保留原 shape，用 5 个种子。
4. DRKernel 的 JSON `globals` 控制原输入生成器，`inputs` 记录并校验实际 dtype/shape；不会用无约束 randn 替换 randint 标签、mask、one-hot、softmax 等原生成逻辑。更改 shape 时应同时调整相应 globals，单独改描述会报不匹配。
5. 1135 个 DRKernel 有 5 套不同输入规格，842 个使用同规格的 5 个种子。不是所有任务都有 5 个不同形状。
6. DRKernel 原 `get_inputs` 及其内部引用统一改名为私有 `_make_case_inputs`；公开输入接口只有 `get_input_groups()` 和 `get_init_inputs()`。保留模型和初始化的计算语义（部分初始化函数调用输入 helper 推导形状，其引用同步改名）。强制读取同名 JSON，缺文件直接报错，不提供内嵌用例回退；随机生成恢复调用前 CPU torch RNG 状态。

## 接入训练与评测

先将整个 `op_tasks` 目录部署到 Polar 服务可读取的位置，将**实际使用的 profile** 中
`operator_runtime.task_assets_dir` 指向该目录，确保 agent prepare 和 judge prepare 均使用这些同名 JSON。
不要仅切训练 JSONL：VIME 当前只通过 `task_source` 附带 Python 源码，评测流程会提前检查 JSON 是否存在。
不能保留评测端旧的 NPUKernelBench/CANN 全量 JSON，否则会用错用例数或因非 5 行而报错。

本机训练入口在评测端部署完成后使用：

```bash
source /workspace/vime/data/operator_tasks_merged_5case/training.env
bash /workspace/vime/scripts/start_sync_hybrid.sh
```

`training.env` 只覆盖数据路径；不会修改模型、并行配置、reward 或 batch size。现有启动脚本默认数据仍保留，未启动或重启任何服务。

## 校验范围

全部清单身份、文件配对、5 行 JSON、源文件校验和、prompt 精确替换及 Python 语法已检查。DRKernel 原源码 AST 除输入 helper 的定义和引用改名外保持不变。
转换时使用 meta 张量检查 DRKernel 输入规格，不分配实际输入大张量、不调用 NPU。
配套 CPU 测试覆盖真实形状变化、种子复现、随机状态恢复、JSON 覆盖、改名后加载及初始化依赖保护。
完整模型的五用例正确性、资源占用和远端评测仍需实机验证；未声称所有新增形状均已通过模型 forward。

## 重建

```bash
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 scripts/merge_operator_datasets.py --output /path/to/new/output
TORCH_DEVICE_BACKEND_AUTOLOAD=0 python3 tests/test_merge_operator_datasets.py
```

转换器拒绝覆盖已有输出。原始三套数据没有修改。
