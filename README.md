# 门控循环 Transformer 的小型机制复现与稳定性分析

大模型技术基础课程期末项目。项目已完成机制复现、十组三种子正式实验、逐轮稳定性诊断及结果可视化，正在收尾最终报告与公开交付检查。

## 组员与分工

> 四个成员槽位的主责已经划分；提交前请填入真实姓名、学号和 GitHub 账号，并随实际协作情况更新本表。不根据代号推测成员身份。

| 姓名 | 学号 | GitHub 账号 | 主责角色 | 负责模块与交付 |
| --- | --- | --- | --- | --- |
| 成员 A（姓名待填） | 待填写 | 待填写 | 模型与机制 | 标准 Transformer 基线、共享层循环、门控写回及机制正确性测试 |
| 成员 B（姓名待填） | 待填写 | 待填写 | 数据与训练 | 合成任务生成与划分、训练流程、配置加载、随机种子和日志 |
| 成员 C（姓名待填） | 待填写 | 待填写 | 实验与稳定性 | 预算核算、评价与统计、循环与门控诊断、多种子复验 |
| 成员 D（姓名待填） | 待填写 | 待填写 | 工程与交付 | 测试与 CI、实验记录与可视化、复现文档、演示与提交检查 |

主责成员对该模块的最终结果负责，同时参与联调、交叉检查和文档审阅。任务较大时，由主责成员在 Issue 中拆分并邀请其他成员协作，不把模块变成互不检查的独立部分。

## 选题背景

循环 Transformer 通过重复执行共享参数的模块，在不增加唯一参数数量的情况下增加有效计算深度。智谱在 [GLM-5.4](https://z.ai/blog/glm-5.4) 中采用了 Loop Transformer，将预训练基座中的一组中间层循环执行两轮，并使用逐 token 门控控制每次更新的写回比例。

本项目面向单张 8GB 显存 RTX 4070 和 3–4 周课程周期，复现小型模型上的循环计算与门控更新机制，并研究参数规模、计算成本、任务表现和训练稳定性之间的关系。文献调研、官方口径和资料入口见 [references/research-notes.md](references/research-notes.md)。

## 项目边界

### 核心任务

1. 复现 Loop Transformer 的共享层循环与门控更新机制。
2. 将 Loop Transformer 与普通 Transformer、独立权重展开模型及训练预算匹配模型进行对比实验。

### 研究问题

- 相同参数规模下，增加共享层循环能否提升需要多步计算的任务表现？
- 与有效深度和计算量接近的展开模型相比，权重共享会损失多少性能、节省多少参数？
- 门控更新能否降低迭代过程中的数值波动，并让后续循环产生有效修正？
- 循环带来的表现提升需要付出多少训练和推理成本？

### 暂不纳入核心范围

- 复现 GLM-5.4 的完整训练流程、模型权重或大规模评测结果。
- 稀疏注意力索引复用等大规模推理系统实现。
- 自适应停止等尚未纳入基础版本的复杂机制。

完整实验口径和阶段产出见 [docs/project-plan.md](docs/project-plan.md)。

## 实验设计概览

| 模型 | 作用 |
| --- | --- |
| 普通 Transformer | 参数规模接近的基线 |
| 门控循环模型 | 共享中间层并循环 1、2、4 轮 |
| 无门控循环模型 | 验证门控写回的作用 |
| 独立权重展开模型 | 在相近有效深度与计算量下检验权重共享的代价和收益 |
| 训练预算匹配模型 | 在相近训练计算预算下比较循环与其他计算分配方式 |

主要指标包括任务表现、按难度分层的表现、参数量、训练与推理计算量、实际耗时、显存、隐藏状态范数、梯度稳定性和门控分布。所有实验需要固定随机种子并至少重复三次。

## 仓库结构

```text
.
├── .github/                 # CI、Issue 表单与 PR 模板
├── configs/                 # 正式实验与冒烟实验配置
├── docs/                    # 项目方案与协作说明
├── experiments/             # 实验记录、结果索引与生成的图表
├── references/              # 文献调研与资料入口
├── src/loop_transformer/    # 配置、任务、模型、训练与计算量估算
├── temp/                    # 课程要求原件
├── tests/                   # 自动化测试
├── CONTRIBUTING.md          # 协作流程与提交规范
├── LICENSE                  # MIT 许可证
└── pyproject.toml           # 依赖、打包与工具配置
```

## 环境依赖与安装

需要 Python 3.10 或更高版本。运行时依赖为 PyTorch 2.3 或更高版本、NumPy 和 PyYAML；开发与报告工具包括 pytest、Ruff、pre-commit 和 matplotlib。

### Windows PowerShell

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
pre-commit install
```

Linux 或 macOS 激活虚拟环境的命令为 `source .venv/bin/activate`。

NVIDIA 显卡建议根据驱动和 CUDA 版本，从 [PyTorch 官方安装页面](https://pytorch.org/get-started/locally/) 选择对应命令安装 GPU 版。安装后检查显卡是否可用：

```bash
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

## 开发与检查

当前已提供首版模运算操作复合任务、标准 Transformer 基线、共享层循环的直接写回/逐 token 门控写回模型、独立权重展开配置、训练计算预算匹配配置、训练/评测命令、逐轮诊断及结果报告命令。

```bash
ruff check .
ruff format --check .
pytest
```

运行最小基线流程：

```bash
python -m loop_transformer.train --config configs/experiments/e0-baseline-smoke.yaml
```

循环机制的最小验证命令：

```bash
python -m loop_transformer.train --config configs/experiments/e1-direct-loop-smoke.yaml
python -m loop_transformer.train --config configs/experiments/e1-gated-loop-smoke.yaml
```

记录逐批损失、梯度范数、损失尖峰和逐轮门控/隐藏状态诊断：

```bash
python -m loop_transformer.train --config configs/experiments/e1-gated-loop.yaml --diagnostics
```

`--diagnostics` 默认写入已忽略的 `outputs/diagnostics/<实验编号>/`，不覆盖正式结果。逐轮统计对所有 token 的 L2 范数和标量门控取均值；门控饱和定义为 `g < 0.05` 或 `g > 0.95`。训练损失尖峰定义为高于前 50 步滚动中位数加 `max(4 × 1.4826 × MAD, 0.1)`，前 20 步为预热期。该规则用于跨模型比较异常频次，不替代显著性检验。

从已忽略的正式运行和诊断目录重新生成表格、配对统计与图片：

```bash
python -m loop_transformer.report
```

输出写入受版本控制的 `experiments/results/`，包括可读汇总 `README.md`、完整数值 `summary.json` / `diagnostics-summary.json` 和五张 PNG 图。不要手工编辑生成文件；修改统计或绘图逻辑后重新运行命令。

冒烟命令输出到已忽略的 `outputs/runs/<实验编号>/`，用于验证数据、训练和评价链路，不作为正式比较结果。当前十组正式配置均已完成三种子运行（共 30 次）；结果与限制见下文和 `experiments/records/`。

当前公平对照配置：

| 配置 | 作用 | 唯一参数量 | 前向层槽数/步 | 训练步数 |
| --- | --- | --- | --- | --- |
| `e0-baseline.yaml` | 标准基线、参数匹配参照 | 800,928 | 4 | 3000 |
| `e4-direct-loop1.yaml` | 直接循环 1 轮、与基线等价锚点 | 800,928 | 4 | 3000 |
| `e1-direct-loop.yaml` | 共享中间层、直接写回两轮 | 800,928 | 6 | 3000 |
| `e4-direct-loop4.yaml` | 共享中间层、直接写回四轮 | 800,928 | 10 | 3000 |
| `e4-gated-loop1.yaml` | 共享中间层、门控写回 1 轮 | 833,953 | 4 | 3000 |
| `e1-gated-loop.yaml` | 共享中间层、逐 token 门控写回两轮 | 833,953 | 6 | 3000 |
| `e4-gated-loop4.yaml` | 共享中间层、逐 token 门控写回四轮 | 833,953 | 10 | 3000 |
| `e2-unrolled-loop2.yaml` | 独立权重展开、深度与计算量匹配 | 1,196,448 | 6 | 3000 |
| `e3-baseline-budget-direct.yaml` | 匹配直接循环训练计算量的标准基线 | 800,928 | 4 | 4492 |
| `e3-baseline-budget-gated.yaml` | 匹配门控循环训练计算量的标准基线 | 800,928 | 4 | 4740 |

计算量使用 `python -m loop_transformer.compute --config <配置>` 复算。估算器统计前向矩阵乘 FLOPs，包括层投影、注意力乘积、前馈网络、输出头和门控网络；不统计归一化、激活、softmax、嵌入查表与反向传播。两条 E3 预算匹配配置与对应循环模型的估算训练计算量差异均小于 0.01%。E4 只改变循环轮数、没有配套预算匹配基线，因此只用于比较相同 3000 步下的轮数效应。

提交代码前安装的 pre-commit 钩子会自动执行代码检查与格式化。团队分支、提交和实验记录要求见 [CONTRIBUTING.md](CONTRIBUTING.md)。

## 实验结果

2026-12-16 完成全部正式三种子实验。E0–E3 首轮运行与 E4 轮数消融的核心训练/模型代码版本分别记录在各自实验记录中；每项均使用相同任务种子、数据和优化设置。数值为三个预选种子的均值 ± 样本标准差。

| 实验 | 验证准确率 | 测试准确率 | 测试 4 步准确率 | 唯一参数量 |
| --- | --- | --- | --- | --- |
| [标准四层基线](experiments/records/e0-baseline.md) | 0.3958 ± 0.0332 | 0.4336 ± 0.0681 | 0.2917 ± 0.0361 | 800,928 |
| [直接循环 1 轮](experiments/records/e4-direct-loop1.md) | 0.3958 ± 0.0332 | 0.4336 ± 0.0681 | 0.2917 ± 0.0361 | 800,928 |
| [直接写回循环两轮](experiments/records/e1-direct-loop.md) | 0.3776 ± 0.0226 | 0.3841 ± 0.0328 | 0.1823 ± 0.0180 | 800,928 |
| [直接写回循环四轮](experiments/records/e4-direct-loop4.md) | 0.3346 ± 0.0158 | 0.3385 ± 0.0098 | 0.1667 ± 0.0090 | 800,928 |
| [门控写回循环 1 轮](experiments/records/e4-gated-loop1.md) | 0.3529 ± 0.0254 | 0.3594 ± 0.0117 | 0.1927 ± 0.0549 | 833,953 |
| [门控写回循环两轮](experiments/records/e1-gated-loop.md) | 0.3906 ± 0.0684 | 0.3854 ± 0.0606 | 0.2031 ± 0.0681 | 833,953 |
| [门控写回循环四轮](experiments/records/e4-gated-loop4.md) | 0.3464 ± 0.0451 | 0.3268 ± 0.0569 | 0.1927 ± 0.0393 | 833,953 |
| [独立权重展开六层](experiments/records/e2-unrolled-loop2.md) | 0.3711 ± 0.0338 | 0.3789 ± 0.0238 | 0.1927 ± 0.0393 | 1,196,448 |
| [预算匹配基线：直接循环](experiments/records/e3-baseline-budget-direct.md) | 0.6836 ± 0.1141 | 0.7044 ± 0.0508 | 0.4271 ± 0.0325 | 800,928 |
| [预算匹配基线：门控循环](experiments/records/e3-baseline-budget-gated.md) | 0.7201 ± 0.1057 | 0.7279 ± 0.1028 | 0.4115 ± 0.1097 | 800,928 |

主要观察如下：

- 直接循环 1 轮在三个种子上与标准基线逐项完全一致，验证了单轮边界实现；固定 3000 步时，2 轮和 4 轮直接循环的测试准确率依次降至 0.3841 和 0.3385，且估算训练计算量从 1 轮的 `5.51e12` 增至 `8.25e12` 和 `13.72e12` FLOPs。增加循环在当前预算下没有带来收益，反而使优化变差。
- 门控在 1 轮和 4 轮都没有优于同轮数直接循环：1 轮低 7.42 个百分点，4 轮低 1.17 个百分点但种子间差异方向不一致；门控 2 轮比 1 轮高 2.60 个百分点，但 4 轮又比 2 轮低 5.86 个百分点。没有证据表明门控逆转轮数增加带来的下降。
- 两轮参数匹配时，直接循环在相同步数下没有超过标准基线；两轮门控与直接写回的平均测试准确率几乎相同，当前样本不足以判定门控带来稳定收益。
- 与相同估算计算量的六层独立展开相比，两轮直接循环平均测试准确率接近，但少约 33% 参数；当前结果未显示明显的共享性能损失。
- 把相同训练计算量用于增加标准四层基线的优化步数，4492 步与 4740 步基线分别达到测试准确率 0.7044 和 0.7279，比对应循环模型的 0.3841 和 0.3854 分别高约 32 和 34 个百分点。当前任务和预算下，延长较浅模型训练比增加循环计算更有效。
- 稳定性诊断复验了基线、直接循环和门控循环各三个种子，9 次运行均无非有限损失或梯度。按预先定义的尖峰规则，三者分别记录 7、1、4 次训练损失尖峰，当前证据不支持门控比直接循环更少尖峰，反而直接循环更少。
- 门控均值约 0.37，但饱和比例由第一轮的 37.7% 升到第二轮的 42.3%，有效更新比由 0.327 降到 0.292。第二轮仍有非零修正，但门控同时压低了更新幅度，且未带来准确率收益。

完整表格、配对种子差异、精确符号翻转检验和五张对比图见 [experiments/results/README.md](experiments/results/README.md)，逐轮诊断的完整口径与解释见 [稳定性诊断记录](experiments/records/stability-diagnostics.md)。测试集每个难度仅 64 条、每组只有三个种子，配对符号翻转检验的最小双侧 p 值为 0.25，因此这些是描述性结果，不作总体显著性结论。

## 当前进度

- [x] 确定选题与项目边界
- [x] 完成初步文献调研
- [x] 建立仓库协作规范与 Issue/PR 模板
- [x] 配置基础代码质量工具与持续集成
- [x] 明确四个成员槽位的主责分工
- [x] 确定首版模运算操作复合任务与小模型基线配置
- [x] 实现标准 Transformer 基线与最小训练/评测流程
- [x] 完成首版任务可学习性诊断
- [x] 实现中间共享层循环、直接写回与逐 token 门控写回
- [x] 完成循环/门控机制测试与 GPU 冒烟验证
- [x] 建立独立权重展开与训练计算预算匹配配置
- [x] 实现前向矩阵乘计算量估算与预算一致性测试
- [ ] 补全组员姓名、学号与 GitHub 账号（分工已明确）
- [ ] 建立远端公开仓库并配置主分支保护
- [x] 运行三种子的正式基线
- [x] 运行直接写回与门控写回的三种子正式对照
- [x] 完成六组主要配置的三种子正式对照
- [x] 完成逐轮门控、隐藏状态与训练稳定性分析
- [x] 完成结果可视化与多种子配对统计
- [x] 完成直接/门控循环 1、2、4 轮的三种子消融
- [ ] 补充更多随机种子或更长训练/预算匹配复验
- [ ] 补充最终运行命令、实验结果、许可证来源和贡献记录

## 参考资料

- [GLM-5.4: Toward Generalized Coding with Our First Loop Transformer](https://z.ai/blog/glm-5.4)
- [Universal Transformers](https://arxiv.org/abs/1807.03819)
- [Looped Transformers as Programmable Computers](https://arxiv.org/abs/2301.13196)
- [Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth Approach](https://arxiv.org/abs/2502.05171)
- [详细调研笔记](references/research-notes.md)
- [课程大作业要求原件](temp/2026大模型技术基础课程大作业.docx)

仅当确认仓库为公开仓库并推送至 GitHub 后，再将仓库链接提交到课程 Moodle 平台。
