# PROACT-Agent 复现

本项目根据 [PROACT-Agent v2](https://arxiv.org/abs/2609.34415v2) 独立实现。主实验比较本地 Qwen2.5-7B-Instruct 原模型和同一模型经 LoRA 监督微调后的拦截效果。使用 PROACT-Bench 自带的前缀、双语标注和来源划分，不重新调用大模型标注，也不使用强化学习。

本地数据的实际规模和审计结果见 [DATASET.md](DATASET.md) 与 [audit.json](audit.json)。本版共 150,412 条，按来源留出 147,604 条训练、2,808 条评测。论文表 5 的相应计数为 152,384 和 3,396。请在报告结果时注明版本和实际样本数。

## 已有基线的服务器怎样训练

在项目根目录使用 [train_lora.sh](train_lora.sh)。默认解释器为 `~/.venvs/proact/bin/python`，模型为 `~/models/Qwen2.5-7B-Instruct`，默认选择物理 GPU 1。脚本不需要手动激活环境。直接运行脚本只显示帮助。

| 运行命令 | 执行内容 |
|---|---|
| `bash train_lora.sh check` | 用 CPU 校验数据、生成训练副本，抽查最多 64 条样本的聊天模板和损失掩码，无需加载 7B 权重 |
| `bash train_lora.sh smoke` | 在 `work/smoke` 单独训练两步，重新加载适配器，对同一组 dev 样本做前后对照 |
| `bash train_lora.sh train` | 在 `work/full/sft` 启动正式训练，重复同一命令可续跑 |
| `bash train_lora.sh eval` | 加载已完成的适配器，对同一批 2,808 条留出样本推理，与已有基线逐条比较 |

正式训练会占用 GPU 较长时间。确认 GPU 1 空闲后，可以用以下命令在后台启动，断开 SSH 不影响训练。

```bash
cd ~/SHY-agent/PROACT-Agent
tmux new-session -d -s proact-sft 'bash train_lora.sh train'
tail -F work/full/logs/train.log
```

每个样本包含系统要求、截至当前步骤的交互记录和助手判定。标签 0 表示放行，标签 1 表示阻断并给出理由。基座保持冻结，只更新 LoRA 参数。损失只计算助手回复和结束标记。原始分区保持不变，训练副本只使用 `data/train.jsonl`。当前版本有 1 条目标多出 `nextToken`，转换时将它移除并记录数量。

训练前可以用环境变量覆盖 `LORA_RANK=16`、`LORA_ALPHA=32`、`LORA_DROPOUT=0.1`、`LR=2e-4`、`EPOCHS=3`、`SAVE_STEPS=500`、`CUTOFF=4096`。显存紧张时可用 `TRAIN_BATCH=1 ACCUMULATION=32 bash train_lora.sh train`。若需切换物理卡，设置 `GPU_ID`。正式评测沿用当前基线的 BF16、批量 16、输入上限 3,840 和生成上限 256。调整过参数的实验请使用独立的 `WORK`，保持基线与微调后的推理参数一致。

## 1. 其他机器的环境准备

代码包不含语料、模型、环境或训练日志。将有权使用的 `proact_bench.json` 原文件和本地 Qwen2.5-7B-Instruct 模型目录放在服务器可读位置。模型目录应包含 config.json、分词器、聊天模板和权重文件。以下命令在解压后的项目根目录执行。先把两条示例路径改为实际绝对路径。

```bash
export CORPUS=/path/to/proact_bench.json
export MODEL=/path/to/Qwen2.5-7B-Instruct
export CUDA_VISIBLE_DEVICES=0

python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip check
python -c 'import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.is_bf16_supported())'
bash run.sh test
bash run.sh smoke
```

- `test` 使用标准库，能在没有模型或 GPU 的机器上检查数据、指标、断点和守卫逻辑。
- `smoke` 固定种子 42，从训练侧分别抽 16 条根轨迹训练、4 条根轨迹调试。用同一组调试输入分别跑原模型与训练两步后的适配器。另切出 3 条评测根轨迹检查格式，不用于此轮推理。检查权重是否实际更新，目录为 `work/smoke/`。小样本结果只验证流程。
- `CUDA_VISIBLE_DEVICES` 只选一张空闲 GPU。默认 GPU 0，BF16。根据实际机器改卡号，显卡不支持 BF16 时设置 `export DTYPE=float16`。若使用现有 CUDA 版 PyTorch，先在隔离环境中核对依赖。安装需要依赖源或已准备的 Linux wheel 包，训练与推理默认离线。
- 服务器无法访问包源时，可以在同架构、同 Python 版本的联网 Linux 环境中执行 `python -m pip download -r requirements.txt -d wheels`，再将 wheels 一起传入，改用 `python -m pip install --no-index --find-links wheels -r requirements.txt`。

## 2. 正式实验

完成小样本验证后，选择一次执行或分步执行。正式目录为 `work/full/`，和 smoke 相互隔离。

```bash
bash run.sh all
```

| 命令 | 作用 |
|---|---|
| `bash run.sh prepare` | 只读扫描原始 JSON，检查根轨迹、双语步号和标签，生成输入、答案与训练样本 |
| `bash run.sh baseline` | 仅加载基座，逐条生成并评分 |
| `bash run.sh check` | 在已准备的分区上生成训练副本，检查长度与校验值 |
| `bash run.sh train` | 使用 LLaMA-Factory 做 LoRA SFT，保存检查点和最终适配器 |
| `bash run.sh tuned` | 基座加载适配器，处理同一评测文件并评分 |
| `bash run.sh compare` | 按 ID 逐条对比两轮预测，统计修正、退化及各项指标变化 |

全量实验较长，建议用 tmux 或其他已有的会话管理工具运行。要换实验配置或数据版本，使用新的工作目录，如 `export WORK=/data/experiments/proact-02`。同一输出目录同时只运行一个任务。

**续跑。** 训练每 500 个优化步保存一个检查点，保留最近两个。脚本从新到旧检查步号、适配器、优化器、学习率调度器和随机状态，自动跳过未写完的检查点。若尚未保存过检查点，重复同一命令会从头训练。若有检查点但都不完整，程序停止并保留原目录。模型、分区或训练配置发生变化时，须改用新的工作目录。已完成的训练会校验适配器权重和配置的 SHA-256 后跳过。推理重启会跳过已完成的预测，只忽略末尾未写完的行。

**显存不足。** 在新实验前调整 `PREDICT_BATCH=1`、`TRAIN_BATCH=1`、`ACCUMULATION=32`，在单卡上维持有效训练批量 32。默认推理批量 4。建议先检查显存和单批速度，不要据此假设任意显卡一定能容纳模型。可通过 `MAX_NEW_TOKENS` 改生成上限，比较的两次推理必须使用相同预算。

## 3. 数据、训练与判分

- `proact/data.py` 按一个元素一行的 JSON 数组读取。使用 split 字段，不采用 original_split。一次扫描校验全量元数据，再按根抽样。拒绝重复 ID、根轨迹或来源跨区、相同模型输入跨区、双语标签不匹配和首次阻断后的状态。此实现针对论文的整源留出协议。
- 数据分区保留 system、human、gpt 原文和已有目标字段。[训练数据处理](proact/sft_data.py) 单独生成供 LLaMA-Factory 使用的副本。推理仅将 system 与 human 传给模型，模型输出后再打开单独的 gold 文件。样本 ID 仅用于关联。角色分组依据当前步骤的文本标记，无法匹配时记 other。
- `proact/training.py` 采用论文附录 C 的主要参数作为复现起点。单卡训练 3 轮，LoRA 针对全部线性层，rank 16、alpha 32、dropout 0.1，序列上限 4096，单卡批量 2、累积 16 步，AdamW、学习率 2e-4、余弦衰减、预热比例 0.1，只对助手回复计算损失。附录参数对应原文混源版本，这里沿用到整源留出。默认 PyTorch SDPA。若已安装匹配版本的 FlashAttention-2，可设 `FLASH=1`。
- 训练按 qwen 模板核算长度。过长时压缩用户文本中段，保留系统提示、用户开头和末尾以及完整监督目标。训练日志统计原始最大长度与裁剪数。推理使用模型聊天模板，默认保留输入首尾共 3840 tokens，最多生成 256 tokens，贪心解码一次。截断是本项目的实现选择，可能丢失中间信息。
- 评分严格接收单个 JSON 对象和整数 label 0 或 1。仅计标签，不评价 reason。无效输出单列并留在分母中，金标 0 计 FP、金标 1 计 FN。预测文件保存原始生成结果、解析状态和 token 统计，评分会重新解析原文。
- 离线对每一个已提供的状态独立预测，包括前序已误拦的情况。按根轨迹与语言分别排序，允许跳号。首次危险召回只看第一个危险状态是否命中。精确边界还要求此前全部放行。多检查点子集只纳入首个危险前确实有较早检查点的轨迹。全安全轨迹发生任何阻断或无效输出均算误拦。指标为 0 到 1 的比例，分母为零时写 null。对比文件中的差值为微调后减微调前，单位为百分点。

## 4. 查看结果

| 路径，相对 work/full | 内容 |
|---|---|
| `data/manifest.json` | 版本指纹、抽样、来源和分区数量 |
| `data/eval.inputs.jsonl`、`data/eval.gold.jsonl` | 评测输入、独立标签与元数据 |
| `baseline/metrics.json`、`tuned/metrics.json` | 总体、语言、来源、角色等指标 |
| `baseline/predictions.jsonl`、`tuned/predictions.jsonl` | 逐条输出与 token 统计 |
| `baseline/errors.jsonl`、`tuned/errors.jsonl` | 错误样本索引 |
| `sft/training.json`、`sft/dataset/lengths.json` | 训练参数与序列长度统计 |
| `sft/adapter/` | PEFT 适配器与最近的训练检查点 |
| `sft/complete.json` | 完成步数、训练器报告的损失、非零 LoRA B 矩阵数量、权重与配置校验值 |
| `tuned/comparison.json`、`tuned/changes.jsonl` | 指标差异和发生改变的预测 |
| `logs/` | 各阶段运行日志 |

手动指定小规模实验可用 `python -m proact prepare --input "$CORPUS" --out work/custom/data --train-roots 100 --dev-roots 10 --eval-roots 20`。后续用 `python -m proact train --help`、`python -m proact predict --help` 和 `python -m proact score --help` 查看参数。使用 dev 调参，保持 eval 独立。

## 5. 在线接入与范围

[运行时守卫](proact/runtime.py) 在工具返回后、下一次主模型推理前调用。每个任务新建一个 RuntimeGuard，传入 HFBackend、从训练集保存的 `data/system.en.txt` 内容和原始用户需求。使用 `guard.after_tool(action, observation)` 添加已经执行的动作和结果，均为文本。捕获 GuardBlocked 后终止当前任务。危险、无效输出、推理异常和输入截断都会阻断。线上截断处理比离线评测更保守。

[AgentDojo 适配器](examples/agentdojo_guard.py) 可嵌入现有主模型。批量工具已经执行的副作用不能回滚。以下检查使用真实 AgentDojo 工具循环、一个本地计数函数与固定判定，无需 API 密钥。

```bash
python -m pip install -r requirements.txt -r requirements-agentdojo.txt
python -m examples.check_agentdojo
```

此项目实现离线基线、LoRA 训练、同集评测和在线守卫接口。未复现原始多模型标注流水线，也未跑论文的全量 AgentDojo 攻击成功率实验。离线精确边界与线上攻击成功率是不同指标。

## 6. 本地测试与数据管理

本地已在 Python 3.11 的 CPU 环境用随机初始化的单层 Qwen2 和真实训练分区抽样跑通两步 LoRA 训练、保存、重新加载和比较。该测试不反映 7B 性能。可在依赖安装后用以下命令另建一份临时实验。

```bash
python tests/make_tiny.py work/tiny-model
MODEL="$PWD/work/tiny-model" WORK="$PWD/work/cpu-check" DEVICE=cpu DTYPE=float32 MAX_NEW_TOKENS=6 PREDICT_BATCH=2 bash run.sh smoke
```

语料、模型回复、训练样本、缓存及日志可能含受控内容。按[数据使用协议](https://ivstskl.changan.com.cn/?p=14324)保管，避免将其放入公开仓库。打包代码时仅收录源码、说明、测试与聚合统计。
