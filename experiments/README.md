# 实验目录与记录

本目录保存实验编号、轻量级结果索引和可复现记录。当前十组正式配置均已完成三种子实验，覆盖首轮主对照、计算预算匹配与循环 1/2/4 轮消融；逐轮门控/隐藏状态诊断和统一可视化也已完成，最终报告仍在后续计划中。

## 建议结构

实现实验流程后逐步形成以下结构：

```text
experiments/
├── README.md
├── records/             # 每个正式实验一份 Markdown 记录
├── results/             # 由报告脚本生成的小型汇总表、统计 JSON 和图片
└── scripts/             # 薄封装运行脚本；可复用逻辑位于 src/（需要时建立）
outputs/
└── runs/                # 生成产物，不进入 Git
    └── <experiment-id>/
        └── seed-<n>/
```

当前已建立 `records/` 保存正式实验和诊断记录，并由 `python -m loop_transformer.report` 生成 `results/`。模型可复用逻辑位于 `src/`，暂不为每个实验复制运行脚本；需要实验专用编排时再建立 `scripts/`，不要提前加入空脚本或占位数据。

## 编号与状态

- 实验编号使用小写字母、数字和连字符，建议采用 `<阶段>-<研究对象>-<关键变体>`，例如 `e2-gated-loop4`。编号一经用于正式记录，不再表示另一组设置。
- 配置中的实验标识、记录文件名和输出目录名保持一致。报告中的实验编号必须能定位到唯一记录。
- 记录开头标明 `计划中`、`运行中`、`已完成`、`受阻` 或 `已放弃`，并在本文件的结果索引中同步。状态变化保留原计划说明，不把失败实验改名为未发生。
- 冒烟调试可以只保留轻量日志，不必全部编号；用于支持结论的运行必须成为正式记录。被替代的正式记录保留，并由新记录链接。

## 正式记录的最低内容

在 `experiments/records/<experiment-id>.md` 中至少记录：

```markdown
# <experiment-id>：<一句话研究问题>

- 状态：计划中 / 运行中 / 已完成 / 受阻 / 已放弃
- 日期：<开始和完成日期>
- 代码版本：<可定位的 Git 提交哈希；有未提交改动时明确说明>
- 配置：<仓库内路径与对应提交>
- 环境：<Python、PyTorch、CUDA/驱动、CPU、GPU 和精度>
- 运行命令：<完整命令与工作目录>
- 随机种子：<全部计划内种子，以及任何缺失或失败种子的原因>
- 原始产物：<outputs 或受控存储中的目录；不要粘贴密钥>

## 问题与假设
<本次实验检验什么，预期或竞争性解释是什么。>

## 对照与预算
<主要匹配目标、模型间实际参数量/深度/计算量和训练步数差异。>

## 结果
<任务指标、分难度结果、多种子均值与波动、资源开销。>

## 稳定性与机制证据
<损失异常、梯度、每轮隐藏状态和门控分布；没有观察到的现象也说明。>

## 解释、限制与后续
<哪些是观察，哪些是解释，哪些仍未验证；是否需要在相同预算下补充对照。>
```

同一实验包含多个模型或多个种子时，可在同一记录中汇总，但必须保留每个设置的配置和全部种子，而不是只链接最佳一次运行。

## 生成产物与版本管理

- `outputs/`、`runs/`、`checkpoints/` 和日志文件已被忽略，用于放置完整日志、逐批指标、检查点以及临时配置快照。它们用于审计和补充分析，不作为代码提交。
- 可以提交很小的 Markdown/CSV/JSON 汇总表和从记录脚本生成的图片，但必须先确认它们不含敏感信息、个人路径和明显失真的数据。提交汇总时保留生成脚本与原始运行标识。
- 不提交原始数据集、下载模型权重或额外训练产物。需要外部数据时在记录中写明来源、版本、许可证和获取方法。
- 同一实验重新运行时创建新目录或新编号，不覆盖已经用于报告的原始输出。清理大文件前先确认汇总表、图和运行信息已经核验并有可重复获取的方法。

## 结果索引

已完成的正式实验：

| 实验编号 | 状态 | 问题 | 主要对照 | 记录 | 配置 |
| --- | --- | --- | --- | --- | --- |
| e0-baseline | 已完成 | 标准四层模型的任务表现 | 参数匹配与预算匹配参照 | [记录](records/e0-baseline.md) | [配置](../configs/experiments/e0-baseline.yaml) |
| e4-direct-loop1 | 已完成 | 直接循环 1 轮是否与标准基线等价 | 与 e0 同参数、同层槽、同计算量 | [记录](records/e4-direct-loop1.md) | [配置](../configs/experiments/e4-direct-loop1.yaml) |
| e1-direct-loop | 已完成 | 固定参数下直接循环两轮是否有效 | 与 e0 参数和步数相同；与门控循环对照 | [记录](records/e1-direct-loop.md) | [配置](../configs/experiments/e1-direct-loop.yaml) |
| e4-direct-loop4 | 已完成 | 固定步数下直接循环从 2 轮增至 4 轮的效果 | 与 e1-direct-loop 同参数和步数，计算量更高 | [记录](records/e4-direct-loop4.md) | [配置](../configs/experiments/e4-direct-loop4.yaml) |
| e4-gated-loop1 | 已完成 | 单轮门控相对单轮直接写回的作用 | 与 e4-direct-loop1 同结构，增加门控网络 | [记录](records/e4-gated-loop1.md) | [配置](../configs/experiments/e4-gated-loop1.yaml) |
| e1-gated-loop | 已完成 | 逐 token 门控是否改善直接循环 | 与 e1-direct-loop 共享范围和轮数相同 | [记录](records/e1-gated-loop.md) | [配置](../configs/experiments/e1-gated-loop.yaml) |
| e4-gated-loop4 | 已完成 | 门控循环从 2 轮增至 4 轮的效果 | 与 e1-gated-loop 同参数和步数；与 e4-direct-loop4 对照 | [记录](records/e4-gated-loop4.md) | [配置](../configs/experiments/e4-gated-loop4.yaml) |
| e2-unrolled-loop2 | 已完成 | 独立权重相对共享权重的代价与参数节省 | 与 e1-direct-loop 深度、步数和计算量相同 | [记录](records/e2-unrolled-loop2.md) | [配置](../configs/experiments/e2-unrolled-loop2.yaml) |
| e3-baseline-budget-direct | 已完成 | 同等训练计算预算下延长标准训练是否优于直接循环 | 与 e1-direct-loop 估算计算量匹配 | [记录](records/e3-baseline-budget-direct.md) | [配置](../configs/experiments/e3-baseline-budget-direct.yaml) |
| e3-baseline-budget-gated | 已完成 | 同等训练计算预算下延长标准训练是否优于门控循环 | 与 e1-gated-loop 估算计算量匹配 | [记录](records/e3-baseline-budget-gated.md) | [配置](../configs/experiments/e3-baseline-budget-gated.yaml) |

辅助诊断复验不改变正式任务指标，单独归档：

| 记录 | 状态 | 用途 | 原始诊断产物 |
| --- | --- | --- | --- |
| [稳定性诊断复验](records/stability-diagnostics.md) | 已完成 | 复验 `e0-baseline`、`e1-direct-loop`、`e1-gated-loop` 各三个种子的逐批波动、逐轮状态与门控分布 | `outputs/diagnostics/`（不进入 Git） |

轻量级结果、配对统计和图表见 [results/README.md](results/README.md)。

## 结果解释底线

每个结论都应能回答：与哪个模型比较、控制了哪些变量、实际预算差多少、用了哪些种子、波动多大、结论是否只在某个难度或循环次数下成立。图表应同时给出对照和波动；仅展示单个最佳种子、挑选最容易的样本或把较小训练损失直接写成任务能力提升都不算充分证据。
