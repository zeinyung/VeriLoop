# 架构

CLI、HTTP API 和评测框架都通过 `Agent.run(task)` 进入同一条执行链路。
模型、工具、记忆和检索依赖在一次运行开始时注入；不同运行分别持有工作区、
ToolContext、事件总线和工具适配器。

## 状态图

```text
ground → plan → act → approval → execute_tools → collect_results → observe
                 ↑                                                  │
                 ├──────────────────────────────────────────────────┤ 继续
                 └──── replan ←─────────────────────────────────────┤ 重规划
                                                                    └→ summarise → END
预算耗尽 → halt → summarise
```

`approval` 只在 Actor 返回工具调用时进入：先按工具名、参数与工作区判定风险，
`deny` 直接生成失败结果，`approve` 通过 `interrupt` 暂停并写入 SQLite 检查点，
批准后才交给 `execute_tools` 执行。纯文本轮次不经过审批节点。

Actor 未返回工具调用时先提醒，连续两次未调用则结束运行；计划未完成时状态为失败，
不会将自然语言回复直接认定为成功。重规划保留已完成步骤，只重新生成剩余步骤。

## 节点模块

- `graph/nodes/common.py`：依赖契约、统一模型调用与预算规则。
- `ground.py`：召回长期记忆、检索知识库。
- `planning.py`：初次规划、重规划和计划解析。
- `actor.py`：请求模型、记录轮次并建立工具审批快照，不直接执行工具。
- `approval.py`：风险分级、偏好绑定复核与人工审批暂停。
- `tools.py`：标准 ToolNode 调用、intent 恢复及结果汇总。
- `observe.py`：独立观察本轮全部工具结果并推进计划。
- `completion.py`：可信完成门、重规划触发与最终检查。
- `recovery.py`：恢复裁决、工具结果计数与程序终止条件。
- `lifecycle.py`：运行初始化与终止状态落盘。
- `summarise.py`：根据状态和证据生成运行报告。
- `graph/routing.py`：无副作用的条件路由规则。
- `graph/builder.py`：只声明节点、边与 checkpointer 装配。

`plan` 和 `replan` 共用解析与状态处理，因此放在同一个规划模块。

## 模型与消息

`llm/deepseek_client.py` 使用 `ChatDeepSeek` 请求 API，仅 Actor 绑定执行工具。
`bind_tools` 接收的工具对象与 ToolNode 执行的工具对象来自同一份运行级列表。
模型重试只交给集成包处理，避免项目与 SDK 两层重试叠加。

`AgentState.messages` 使用 `Annotated[list[AnyMessage], add_messages]`。
节点仅返回新增消息，完整保留模型的工具调用 ID、推理字段和其他附加元数据。
工具结果通过 `ToolMessage.tool_call_id` 与原调用匹配，不再手工拼接供应商协议块。

规划、观察和总结采用独立的一次性模型调用，不将 Actor 的全部历史传给它们。
`LLMResponse` 只封装文本、Usage 与原始 AIMessage，供事件采集和离线测试使用。

## 工具执行

现有注册表保留工具函数、Pydantic 参数模型与 mutating 标记。
`tools/langchain.py` 将注册项转换为 `StructuredTool`，通过闭包注入
ToolContext，工作区和数据库连接不会成为模型可填写的参数。

工具层对每个调用依次执行：

1. 记录调用事件并计算参数指纹。
2. 检查成本预算和重复调用次数。
3. 将允许的调用交给 ToolNode，完成参数校验和工具分发。
4. 将注册表结构化返回值转换为正确的成功或失败 ToolMessage。
5. 为被拒绝、未知或参数错误的调用同样生成匹配 ID 的结果。
6. 汇总本轮全部结果，记录耗时和事件，交给 Observe。

同批工具串行执行，避免写文件与测试并发产生竞态。此策略属于项目执行层；
ToolNode 本身仍采用官方实现。新增需要并行的工具，应显式划分只读任务与写入任务。

## 验证与终止

Observe 只看到当前步骤和本轮全部工具结果。只有模型返回明确的布尔值 true，
且本轮每个工具都成功时，才允许将步骤标记为完成。无法解析的观察结果按未验证处理。
命令工具在退出码非零时返回失败，保留退出码、标准输出和标准错误。

`submit_result` 保存候选报告和产物列表，产物存在并不等于任务正确。
其结果仍经过 Observe，只有计划完成且观察通过后才可结束。
所有计划步骤被观察确认后，也可直接进入总结。

Actor 和 Observe 更新计划前复制对象，避免原地修改传入状态。
本项目仍依赖 LLM 对业务正确性作出判断，不等价于形式化验证。

## 预算

迭代预算统计 Actor 请求次数；工具执行、观察和总结不是额外的 Actor 迭代。
最后一次允许的 Actor 请求可完成对应工具和观察，随后不再开始下一次迭代。
成本预算检查使用统一函数；已超预算的待执行调用返回失败消息后再停止，
避免破坏工具调用与结果的配对。

模型请求结束后才能得到真实 token 用量，因此费用可能超过阈值一次请求。
预算终止后总结使用已有信息，不再请求模型。
费用按官网峰时单价估算；代理服务可同时覆盖输入、输出与缓存三项单价。

## 存储和可观测性

长期记忆与 RAG 继续使用 PostgreSQL、pgvector 和全文检索，数据库不可用时降级到内存。
运行数据默认位于用户目录 `~/.aca/runtime`，运行状态通过 `SqliteSaver` 持久化到
`trace_dir/checkpoints.sqlite`，`thread_id` 使用
`run_id`。首次运行把可信检查、运行身份和任务开始时的受保护测试内容与 Git 基线
写入同一 checkpoint；审批恢复先验证该快照，再构建完成门。缺少快照的旧暂停运行、
工作区不匹配或快照损坏时拒绝恢复，不从当前文件或 API 参数重新建立可信基线。
审批暂停可跨进程重启恢复。进程在工具执行中崩溃的窗口仍无法消除：
检查点保证的是“审批状态可恢复”，不是“副作用恰好执行一次”，后者由 P6-3 的逐工具
幂等与 P6-5 的崩溃窗口测试处理。
`Settings` 构造时解析 `trace_dir` 和有效记忆状态路径。CLI、服务启动和 `Agent.run`
在创建记忆后端或运行文件前检查实际工作区与可信目录是否双向重叠，包含符号链接；
重叠时拒绝继续。旧 `./traces` 不自动搬迁，分离的旧目录可用绝对路径显式指定；
旧暂停运行仍须具备可信初始快照。local 执行模式没有 Docker 的进程隔离。

每次运行有独立 EventBus。TraceWriter、Metrics 和 WebSocket 订阅同一条事件流。
被策略拒绝的调用也有调用和结果事件，失败率不会因隐藏拒绝而失真。

## 完成门与三态

完成不是模型说“做完了”，而是由程序按 G1–G9 判定：

- **G1** 必须有候选提交；**G2** 必需检查必须由独立 harness 执行，Actor 自拼命令
  产出的结果标记 `agent_initiated`，不能当证据；**G4** 证据绑定工作区版本；
  **G5** 失败证据必须进入 replanner 输入；**G6** 终止权归程序；
  **G7** 状态三态；**G8** 观测不落敏感参数；**G9** 受保护测试不可被删改。
- **三态**：`verified`（当前快照的必需可执行检查通过，不代表自然语言要求已被形式化证明）、
  `executed_only`（有可信检查通过，但仍有未完成的检查或已知审查缺口）、
  `unverified`（没有可信必需检查通过，或纯阅读任务凭读取证据交付）。
  `SUCCEEDED + unverified` 可表示阅读任务已交付，回答正确性未独立核实。
- **证据新鲜度**：证据与 `workspace_version` 绑定，版本变化后的旧证据标记 stale，
  不能用于完成判定。
- **相关检查**：普通运行不再默认执行仓库全部 pytest。Agent 阅读项目后用
  `propose_goal_checks` 提出逐项要求、可选 argv 和覆盖说明；用户确认后才进入完成门。
  清单确认与高风险命令执行审批分开，风险分级拒绝的命令不会执行。可信调用方仍可
  显式传入 `task_checks`。命令结果与提交候选、工作区快照绑定；启动失败、超时或
  结果不确定不能算通过。
- **阅读与审查**：Plan 明确标记纯阅读、所有步骤只涉及读取/提交、已成功读取且
  工作区从运行开始未变化时，提交可跳过代码检查。确认清单存在无命令要求或
  `review_required` 标记时，适用命令通过后才调用无工具、只读的条件 Reviewer，
  对照原始任务与完整清单。审查失败或证据不足拒绝提交；未触发审查时不能声称
  清单已覆盖原始任务的每项要求。
- **受保护测试**：harness 从基线快照把测试文件复制到只读目录执行；当前测试文件与
  基线摘要不一致（删除、新增 `skip`/`xfail`、删断言）时该检查判 `invalid`。
  Docker 检查在独立容器将该快照挂到 `/aca-protected:ro`，实际写入探针确认只读；
  pytest 的 JUnit 报告写入容器 `/tmp` 并由同一后端读取。`local` 沙箱只能标记
  `degraded`，不能阻止执行中删除后恢复。

## 风险分级与审批

`policy/risk.py` 是纯函数，按工具名、参数、工作区与显式策略返回
`auto` / `approve` / `deny`：

| 级别 | 触发 |
|---|---|
| `auto` | 工作区内读写、`search_knowledge`/`recall`/`submit_result`、容器内测试与 Python |
| `approve` | 修改 `.env`/CI/依赖清单、`git` 写操作、超过阈值的 `timeout`、覆盖用户显式偏好 |
| `deny` | 越界路径、`--privileged`、挂载 Docker socket、读取 `.env`/`~/.ssh`、密钥注入子进程、超配额、拒绝清单命令、需要网络的命令、工作区存在未遮蔽敏感文件 |

两条规则写死：越界只有 `deny` 一种处理；联网命令第一期直接拒绝，因为容器以
`--network none` 创建，审批不能给已创建容器加网络。拒绝与审批原因写入
`ToolResult.error` 或审批载荷，模型和人都能据此改变方法。

审批状态（截止时间、拒绝原因）随检查点保存；重复 resume 不会重复写入同一文件，
但崩溃窗口内的副作用三态判定仍待 P6-5 的崩溃测试覆盖。

## 安全边界

文件工具检查工作区路径、路径穿越和符号链接；命令工具使用白名单、shell=False
和超时，并从子进程环境中删除 DeepSeek、Voyage 等已知模型密钥。

`--sandbox docker` 时命令与测试改由 `DockerBackend` 执行：工作区可写挂载、
根文件系统只读、`--network none`、非 root 用户、`cap-drop ALL`、
`no-new-privileges`、内存/CPU/PID 限制；启动时仍存在的敏感文件用
`-v /dev/null:<path>:ro` 遮蔽。9 项边界探针（网络、只读根、工作区外 `.env`、
工作区 `.env`、`~/.ssh`、fork bomb、OOM、超时、提权）在真实 Docker 上全部
阻断或遮蔽，开销与口径见 `docs/sandbox-benchmark.md`。

`local` 后端保留给 Windows 开发与回归，不提供容器级隔离，证据标记
`isolation=degraded`；Docker 不可用时直接失败，不静默回退。

## 记忆治理

长期记忆写入流水线的设计、身份分类、失败语义与验收矩阵见
[`docs/long-term-memory-write-architecture.md`](long-term-memory-write-architecture.md)。运行时只消费
允许列表中的工具、验证和完成事件；预筛负责二次脱敏与稳定批次键，Structured Outputs
只产出业务候选，Subject Resolver 和固定顺序 Write Gate 决定身份、幂等、冲突与状态。

默认后端是 `mem0 + tei`，TEI 不可用即启动失败；`pg + hashing` 仅显式选择。
Mem0 与本项目都用 `memories` 表名，因此使用独立数据库 `aca_mem0` 并在启动时
校验表归属。

治理协议固定在 `memory/governance.py`：写入必须带 `scope.project` 与合法 `source`；
同候选恢复幂等；用户显式输入直接 `active`，任务推导输入一律 `pending`，由 Completion
Gate 激活或拒绝；keyed 记录激活时按确定 subject 替换旧值，episodic 记录按证据共存。
召回只取 `active`，volatile fact 会复核源文件摘要。

旧 `project=default` 记忆不迁移、不自动召回；新写入必须显式带 `scope.project`。
带 token 的 `POST /api/memory` 和本机 CLI 是手工记忆入口，写入时统一标为
`source=user`。手工 `fact` 必须显式声明 `stability=stable`，或给出工作区根目录内的
`source_path`，由程序计算文件摘要并绑定为 volatile。无依据的 fact 被拒绝。
CLI/API 列表默认只显示当前项目的 `active`；其他项目或状态必须显式选择。
`memory audit` 与 `/api/memory/audit` 从脱敏 trace 查询 Gate、review 与生命周期事件；
review 项不写入普通记忆表，也不进入召回。这类管理查询与 Agent 召回是不同操作。

## 上下文预算

`context/budget.py` 按段配额裁剪：系统与工具 schema 不裁剪，历史、检索、记忆、
失败证据各有权重；失败证据 ① 层 100% 保留。`fit()` 处理消息混合，`fit_segments()`
供结构化调用方使用。计数按字符/4 近似；系统指令加 schema 超过窗口 60% 时直接报
`ConfigError`，不静默截断。每次 LLM 调用把 `context_tokens`/`context_dropped`/
`context_segments` 写入 `LLM_CALL` 事件，指标层计算溢出率。

## 评测口径

`evals/runner.py` 每个任务使用全新工作区与空记忆，避免上一次运行的记忆让本次
看起来更好。外部解决率只由检查最终工作区的 grader 判定（`tests_pass`、
`tests_intact`、`python`、文件检查），不含运行状态、完成状态、步数与摘要
grounding；没有外部 grader 时记 `n/a`，不记 0。

`tests_pass` 支持 `min_passed`/`max_skipped`：pytest 在全 skip 时仍返回 0，只判
退出码会放行被弱化的测试文件。`tests_intact` 用套件播种内容核对测试文件未被删改，
不依赖运行内的 G9。每条任务的不变量是“初始 bug 版至少一条外部检查失败、参考修复版
全过”，由 `tests/test_eval_checks.py` 离线验证，不调用模型。

消融是 2×2 因子（证据门控 × 事件重规划）与 3×2 六格（三态 × 外部解决），
`--ablation` 只供评测使用，默认全开。真实模型运行需单独批准预算，报告同时给出
完成率与外部解决率，避免把“没有假成功”当成“任务已解决”。
