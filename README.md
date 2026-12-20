# Scitrail-Agent

《模式识别与计算机视觉》题目 6。Agent 读科研 Python 仓库，沿目标命令定位配置、数据处理、模型实现与输出，生成项目说明、运行指南、Mermaid 模块关系图和关键代码解释。论文方法条目随任务给出，生成结果标记方法是否在目标路径实际生效，并引用源码行号。

## 安装与运行

需要 Python 3.12、uv 和提供 OpenAI 兼容接口的 Qwen3.5-9B 推理服务。实验使用 [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B) 的 Q8_0 GGUF 量化版本。采集通过 OpenAI 兼容的 llama.cpp 服务进行，每槽位上下文 32768，默认并行运行两个用例。先复用可用端点，或用已准备好的同版模型启动。例如 Windows PowerShell：

```powershell
llama-server --model <本机的Qwen3.5-9B-Q8_0.gguf> --alias qwen3.5-9b --host 127.0.0.1 --port 27878 --ctx-size 65536 --parallel 2
```

模型名称必须通过 `GET /v1/models` 可见，模型响应须返回相同 ID 与输入、输出 Token。端点默认 `http://127.0.0.1:27878/v1`，可通过进程变量 `SCITRAIL_LOCAL_URL` 指定。默认模型 ID 为 `qwen3.5-9b`，可用 `SCITRAIL_LOCAL_MODEL` 指定其他满足课程要求的开放权重模型。默认无密钥，需要鉴权时可提供 `SCITRAIL_LOCAL_API_KEY`。当前实现使用受控只读源码与输入观测，目标训练命令用于定位运行路径。

```powershell
uv sync --locked --extra experiment
uv run --locked --extra experiment scitrail experiment run --case pyg-gdc --out runs/quick-check
uv run --locked scitrail experiment score --out runs/quick-check
```

分析自己的仓库，`--task` 可传包含 `argv`、`cwd`、`paper`、`observations` 的单个任务对象：

```powershell
uv run --locked scitrail analyze --repo bench/sources/pyg --out runs/pyg-docs -- python examples/gcn.py --use_gdc
```

`--revision` 读取项目本地 Git 对象，`--audit off` 使用原全小工作流。默认开启证据核验。产物写到仓库快照之外的输出目录，`trace.json` 记录证据、事实版本和产物状态，`requests.json` 记录实际请求。Word 报告为作业材料，运行 Agent 只需要仓库和模型服务。

## 正式实验与复算

```powershell
uv run --locked --extra experiment scitrail experiment run --out runs/topic6-qwen35-9b
uv run --locked scitrail experiment score --out runs/topic6-qwen35-9b
uv run --locked scitrail experiment verify --out runs/topic6-qwen35-9b
uv run --locked python -m unittest discover -s tests -q
```

运行支持重复传入 `--case` 和 `--arm`。组名为 `mini`、`original`、`audited`。默认 `--workers 2`，单槽服务使用 `--workers 1`。记录中的耗时包含并发下的模型等待。旧 27B 批次可独立离线校验。中断后按原配置加 `--resume`，已完成组 × 用例按摘要复用。中断到半途的用例保留旧轨迹，从头重跑并继续使用原请求预算。正式配置每例最多 32 次请求，单次最多 4096 输出 Token，时间上限 60 分钟，温度 0，种子 42，关闭思考模式。正式结果目录中的 `experiment.json` 保存冻结摘要，`case-scores.csv`、`details.json`、`summary.json` 和 `quality-cost.svg` 由离线评分入口生成。可对部分运行做同样检查，汇总仅统计三组均有终态的配对任务。

原 15 例清单、源码快照、论文条目和 gold 评分来自 Scitrail-MAS。运行输入为目标命令和工作目录、仓库快照、方法条目、公开观测。评测器单独读取答案和源码证据规则。六份上游源码快照的许可证随相应目录附带，Hydra 的 MIT 许可证在其上游 README 内。[测试集说明](bench/README.md)

任务通过沿用旧口径，要求入口与主要行为有正确且足够的源码证据，三份文字文档结构通过。四产物指标另外要求图关系及文档引用覆盖通过。单独报告主要行为证据支持率、方法映射、图边、待核实段落、请求数、Token 和耗时。核验器输出是改进组的运行反馈，离线评分按独立的固定规则重算。

## 复用与个人改动

- 原工作流以 [Scitrail-MAS](https://github.com/sp1kew1ck/scitrail-mas) 独立提交的冻结运行源码为基础，复用仓库检索、结构化事实、论文映射、四类产物渲染和评测规则。历史全小组仅用于迁移验证与复盘。
- 外部基线为 [mini-SWE-agent v3.1.0](https://github.com/SWE-agent/mini-swe-agent/tree/v3.1.0)，固定源码标签对应提交 `eea7bc9f9c5eed05a176203c4eb8734c95d26e1e`。保留上游循环、动作解析、历史截断、反馈与轨迹输出，换成本任务的提示、只读工具和分批提交接口。三个组共用模型传输、产物格式、渲染和评分。
- 个人改动是逐段和逐边核验证据，按失败理由定向搜索、补查、局部改写并复核。结论仍未获支持时显示待核实，缺证据图边从输出图中撤下。提示词随 `scitrail/agent.py`、`scitrail/baseline.py` 和 `scitrail/audit.py` 提交。
