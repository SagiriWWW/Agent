# Aircraft Agent · 核心发布版

2026-11-23同步的本地优先飞行遥测Agent核心，沿用`codex/minimal-core`历史。不是完整研究仓库或认证故障诊断系统。

## 当前能力

- 统一对话工作台：上传CSV/XLSX及规则，模型自主选工具，跨轮追问，集中查看日志、指标和报告。
- 统一数据接口：多文件/工作表探查，重复列按位置绑定，按需查询，数值列显式投影与重命名，生成带来源映射的新dataset_id。
- 确定性分析：画像、缺失检查、IQR/z-score、相关性、规则、FP-growth、图表和HTML/Markdown报告。
- Harness：版本化工具参数、有限请求/工具/输入预算、失败记录；回答完成不等于独立任务验收。
- Evidence v2：节点/链哈希、JSONL追加日志和快照、一致性校验、显式恢复及结构化报告引用检查。
- 知识与时序源码：文档导入、可追溯检索/引用、故障案例、历史时序查询及受约束规则/诊断。数据、文档库和审批记录不随核心版发布。

## 快速运行

Python声明3.11+，实际验证环境见`docs/VALIDATION.md`。

```bash
git clone --branch codex/minimal-core --single-branch https://github.com/SagiriWWW/Agent.git
cd Agent
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[dev]'
cp .env.example .env
python -m uvicorn aircraft_agent.interface.app:app --host 127.0.0.1 --port 8000
```

打开 http://127.0.0.1:8000/ 。在本地`.env`填写OpenAI兼容服务，协议为`chat_completions`，修改后重启。密钥不要提交。上传文件后可输入：

> 先用统一数据接口探查结构；重复字段或含义不明确时先问我。确认数值列后规范化，再做画像和离群检查。未知单位不要猜测，不把离群当物理故障。

原控制台在`/legacy-console`。离线演示无需密钥：

```bash
python -m aircraft_agent.interface.cli --demo
python -m pytest -q
python -m aircraft_agent.interface.cli --verify-evidence-storage outputs/runs/<run_id> --json
```

自带40行`dataset/last_avg/synthetic_demo.csv`为合成演示，不是真实故障数据。关联挖掘默认mlxtend，不携带外部Datamining仓库。

## 发布边界

不包含`.env`、密钥、data语料/索引、真实飞行文件、outputs、研究实验、权重或付费调用记录。

- 通用上传、规范化、离线演示和模块实现可用于自有数据。
- RflyMAD封存案例、MAT目录、真实历史时序和依赖本地知识库的入口未配齐输入，不宣称核心版已有真实数据可用。
- 文档库可以通过模块CLI导入自有合法材料。向量RAG额外需要`.[knowledge]`、嵌入模型和索引；关键词检索不代表向量检索已就绪。
- MAT/ULog可选依赖：`pip install -e '.[flight]'`。二进制日志不是通用上传接口自动支持的格式。
- 未知单位/时间域/语义保持未知，不自动同步、插值、补值或归因。本地哈希不证明真实性、结论正确性或外部不可抵赖。
- 本轮发布验证没有真实LLM调用，不提供正式诊断指标、独立泛化、在线延迟或稳定Agent成功率结论。

## 核心结构

`src/aircraft_agent/`为正式源码；`agent_mvp/`仅兼容层。`agent/`负责模型与工具循环；`telemetry/ tools/ common/`提供确定性分析、数据接口和契约；`evidence/`负责完整性与恢复；`knowledge/ fault_knowledge/ fault_history/ fault_rules/`提供知识/时序/规则；`interface/`提供Web与CLI。

`tests/`是独立核心回归集合，不是完整研究测试集。[操作规范](docs/skills/data-intake/SKILL.md) · [验证与范围](docs/VALIDATION.md)。旧MVP文档是历史记录，以本README和VALIDATION为当前发布依据。本地开发分支、stash与GitHub main不在本次更新范围。
