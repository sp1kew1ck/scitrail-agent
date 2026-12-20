# Scitrail-Agent

## 题目 6 个人小作业 · 进行中

- 目标：交付全小模型系统、证据核验改进、mini-SWE-agent 基线、同模型 15 例三组实验和中文 Word 报告。
- 迁移：以 Scitrail-MAS 独立提交版 reproduction/course-repaired 冻结源码为起点。复用原仓库 15 例输入、快照及 v4 金标准。历史全小组归档在 runs/historical-small，迁移复算为 5/15 原交付、3/15 严格交付。
- 实现和验证：三组入口、共用模型预算及请求记录、核验修复、离线核对、报告和打包入口已实现。50 项测试通过。三组均在开发夹具实际输出四类文档。核验组依据源码改写了运行指南的模型和参数解释。Git 导出的干净源码包通过 50 项测试及历史归档复算。正式实验已开始。
- 现场：Windows 本机 llama.cpp 端点 127.0.0.1:27878。正式进程 ID 36624，交付后处理进程 ID 33832，stdout 为 private/formal.log，stderr 为 private/formal.err，退出状态为 private/formal.exit，结果在 runs/topic6。
- 下一步：核查冒烟及批跑。45 个终态后复算，结合真实失败完善报告，渲染检查后打包并确认源代码与提交材料。
