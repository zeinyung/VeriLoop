# 运行时与故障恢复

[返回首页](../README.md) · [状态图](../agent/graph/builder.py) · [路由规则](../agent/graph/routing.py)

![VeriLoop 运行时架构](diagrams/veriloop-architecture.svg)

## 从任务到交付

[Agent.run](../agent/loop.py) 为每次运行组装工作区、执行后端、工具上下文和事件总线。运行通过 `run_id` 关联 SQLite 检查点。一个运行同时只有一个本机执行者，跨机器共享存储时没有分布式租约。

| 边界 | 权威来源 | 关键约束 |
| --- | --- | --- |
| 策略与执行 | [strategy.py](../agent/graph/strategy.py) | `legacy` 逐步推进，`react` 依据反馈行动，`plan_execute` 使用完整路线，普通新 `auto` 最多从 ReAct 升级一次。切换保留预算。 |
| 工具授权 | [approval.py](../agent/policy/approval.py) | 风险策略决定自动执行、审批或拒绝。批准仅适用于原调用及其授权条件，条件失效需重新提议。 |
| 进展与恢复 | [进展计算](../agent/graph/verification_progress.py)和[恢复节点](../agent/graph/nodes/recovery.py) | 记录未解决失败、新诊断和工作区变化。重复失败或停滞可触发调整，计划中的步骤完成不能重置执行预算。 |
| 验收 | [CompletionGate](../agent/graph/verification.py) | `submit_result` 登记候选。执行检查前核对快照，检查期间变化时允许完整重验一次。再次变化则停止。 |

## 中断与恢复

运行中断后先查询状态。服务重启、重新连接 WebSocket 或读取历史均不会接管任务。使用原运行目录和工作区，在核对当前任务后执行 `aca runs resume <run_id>`。恢复可能继续执行命令并产生模型费用。

- 等待审批的任务走原审批流程。确认验收清单与批准命令执行是两项独立决定。
- 恢复时检查原任务、检查点、预算、工作区及沙箱。Docker 任务需保留原镜像 ID 对应的镜像。
- Linux 上，进程拥有工作区且有效 UID 和 GID 均不低于 1000 时，Docker 使用该身份读取权限为 `0600` 的工作区文件。其他情况沿用 `1000:1000`。容器启动和命令派发前核对身份及挂载，普通命令审批绑定执行身份。
- 检查点保存图状态，工具意图日志记录执行前后的信息。已完成调用复用结果，命令副作用无法确认时暂停等待人工核对。

## 上下文与持久化

[上下文模块](../agent/context/)为当前模型请求分配预算。大型输出先脱敏并归档，模型通过授权引用回读所需片段。自动滚动摘要默认关闭，摘要和预览不能代替授权或验收记录。

[长期记忆](../agent/memory/)使用 OpenViking 保存正文，SQLite 记录操作结果、作用域和墓碑。[知识索引](../agent/rag/)使用 PostgreSQL 与 pgvector 检索项目资料。两者可以独立关闭，详见[记忆后端配置](../docker/openviking/README.md)。运行记录、缓存与用户数据应放在公开仓库之外。
