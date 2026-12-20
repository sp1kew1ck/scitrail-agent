# Scitrail-Agent

## 题目 6 个人小作业 · Qwen3.5-9B 正式实验进行中

- 目标：交付全小模型系统、证据核验改进、mini-SWE-agent 基线、同模型 15 例三组实验和中文 Word 报告。
- 已完成：移植 Scitrail-MAS 冻结版工作流和完整 15 例。三组均在开发夹具通过全流程，50 项回归测试通过，历史全小归档迁移复算仍为 5/15 原交付、3/15 严格交付。
- 旧模型：用户停止 27B 批次后，42 条结束轨迹及 14 个配对用例通过离线校验。旧结果保存在 runs/topic6。
- 当前批次：qwen3.5-9b Q8_0，32768 上下文，4096 最大输出，两个并发用例，三组统一。端点返回同模型 ID，两个并发 JSON 探针均通过。正式输出在 runs/topic6-qwen35-9b。
- 运行记录：后台进程号在 private/formal-qwen35.pid，标准输出和错误日志分别为 private/formal-qwen35.log、private/formal-qwen35.err，最终状态在 private/formal-qwen35.exit。
- 下一步：45 个终态后校验、复算、渲染 Word 报告并验收提交包。两套实验归档分别按各自模型核验。
