# 核心发布验证 · 2026-11-23

## 范围

基于GitHub `codex/minimal-core`上一提交cd423167的增量发布。正式源码来自当前本地开发工作区，包括此前未提交的最新对话、统一数据接入、飞行分析、规则与知识模块。原开发工作区不暂存、不提交、不清理；远端main不更新。

包含：src、agent_mvp兼容层、configs、examples、筛选的独立核心测试、预处理操作规范、本发布README、配置示例以及上一版40行合成样本。

不包含：真实data/dataset材料、语料、索引、实验脚本、outputs、周报/论文/研究归档、API密钥、模型、第三方仓库。依赖本地真实材料的集成测试未纳入发布测试集合，不用空夹具伪造通过。

## 发布适配

1. 保留上一版synthetic_demo.csv默认演示路径，不复制原开发目录的真实演示CSV。
2. flight_series.inventory在没有本地MAT验收目录时返回仅有的历史目录或空目录，不抛FileNotFoundError、不伪造记录。新增test_core_release.py覆盖未知MAT拒绝；此前首轮1 failed / 1056 passed / 1 skipped已观察，此修复后完整复跑通过。
3. pyproject增加flight可选依赖scipy/pyulog；保留当前knowledge可选依赖。发布说明与空凭证示例适配独立使用场景。
4. 忽略/data本地材料，防止运行生成的本地目录进入发布。

这几项仅发生在核心发布快照，未修改原开发工作区文件。

## 本轮结果

- Python 3.14，复用本机session17虚拟环境；pyulog由既有session29依赖目录提供。
- `python -m pytest -q`：1058 passed、1 skipped、1个既有FastAPI/Starlette弃用warning，11.34秒。跳过为qdrant_client可选向量后端，未声称向量集成已验收。
- `python -m aircraft_agent.interface.cli --demo`：offline，21步，mlxtend_fpgrowth后端，报告生成。
- `--verify-evidence-storage ... --json`：consistent / ready，JSON快照与JSONL均45节点/记录，valid=true、verified=true。
- TestClient：首页、legacy-console、docs/mvp及workbench.js均HTTP 200。
- `python3 -m pip wheel --no-deps .`：隔离构建成功。wheel仅为源码打包验证，不替代仓库根目录下的可编辑安装；configs/examples/dataset仍需仓库布局。
- diff检查、待发布文件和凭证模式检查在推送前执行。没有读取或复制本地.env，没有真实LLM调用。

未证明：全新环境在线安装、Python3.11兼容性、Windows、完整研究仓库测试、真实模型稳定完成率、真实故障准确率、独立泛化或在线延迟。本地证据一致性不证明物理真实性或外部不可抵赖。

核心分支不应按README中旧日期的历史测试数量作当前结论；本文件为本次发布验证口径。
