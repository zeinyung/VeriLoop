# VeriLoop · 验证驱动的自主编程智能体

VeriLoop 是一个基于 Python 和 LangGraph 的 Coding Agent。给定任务和代码仓库，它可以定位问题、修改代码、运行测试，并根据失败原因调整方案、重新提交。

**每次验收都针对实际提交的代码版本。** Agent 通过 `submit_result` 提交候选版本，独立的验收模块核对工作区版本、文件内容摘要和必需检查的结果。即使上一次测试全部通过，只要代码随后发生变化，旧结果就不能用于验收新版本。

你可以通过 CLI、Web 控制台或 HTTP API 发起任务。命令默认在 Docker 沙箱中执行，需要授权的操作会暂停等待人工审批。任务中断后，可从 SQLite 检查点恢复符合条件的运行。

[系统架构](#系统架构) · [运行示例](#运行示例) · [快速开始](#快速开始) · [设计与实现](#设计与实现) · [回归评测](#回归评测) · [项目来源](#项目来源)

## 系统架构

[![VeriLoop 系统架构。各入口共用 Agent.run，LangGraph 编排行动、工具审批与结果收集，完成判定核验候选版本，重复失败时可进入恢复流程。](docs/diagrams/veriloop-architecture.svg)](docs/diagrams/veriloop-architecture.svg)

每轮工具调用结束后，系统根据结果决定下一步。提交候选版本后才执行相应的验收检查。普通检查失败时，Agent 可以直接修正代码。遇到重复失败或进展停滞时，系统可转入恢复决策。任务暂停或结束后，`Agent.run` 通过 `RunResult` 返回运行状态和验收结论。

## 运行示例

在[这个脚本化用例](evals/tasks/verification.yaml)中，测试要求 `solution.py` 中的 `answer` 等于 `42`。脚本先提交错误答案，再修改文件并重新提交。以下内容根据同一次运行的事件日志整理。

```text
工作区 v0   answer = 0
  verification.recorded   required_unit_tests   failed   exit_code=1
  completion.decided      rejected              unverified

工作区 v1   answer = 42
  verification.recorded   required_unit_tests   passed   exit_code=0
  completion.decided      accepted              verified
  run.finished            succeeded
```

第一次拒绝后，系统清除了失败的候选，保留失败原因，允许 Agent 在剩余预算内修正。第二次提交必须拿到新版本的测试结果。另一个用例 `test-then-break` 把顺序反过来，先通过自测，再把答案改成 `0`。最终验收拒绝了这次提交。

## 快速开始

在仓库根目录创建虚拟环境。推荐使用 [CI 配置](.github/workflows/ci.yml)覆盖的 Python 3.11–3.13。下面的固定用例无需模型密钥、PostgreSQL 或 OpenViking。

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
```

Windows PowerShell 请将激活命令换成 `.\.venv\Scripts\Activate.ps1`。

默认使用 Docker 执行命令。启动 Docker 后，构建一次沙箱镜像，再运行上面的重交用例。

```bash
docker build -t aca-sandbox:latest ./sandbox
python -m evals.runner --suite evals/tasks/verification.yaml --scripted --only rejected-then-corrected-resubmit
```

终端应显示 `pass`。打开 `eval_reports/` 下新生成的 Markdown 报告，查看该用例的 `completion` 列是否为 `verified`。逐次验收事件默认保存在 `~/.aca/runtime/`。

<details>
<summary>没有 Docker 时，如何复现仓库自带的固定用例？</summary>

本地模式直接在宿主机执行代码，不提供容器隔离。仅对已审阅的可信样例使用。以下命令运行全部四个固定用例。

**Bash**

```bash
ACA_SANDBOX=local python -m evals.runner --suite evals/tasks/verification.yaml --scripted --fail-under 1.0
```

**PowerShell**

```powershell
$previousSandbox = $env:ACA_SANDBOX
try {
    $env:ACA_SANDBOX = "local"
    python -m evals.runner --suite evals/tasks/verification.yaml --scripted --fail-under 1.0
} finally {
    $env:ACA_SANDBOX = $previousSandbox
}
```

</details>

<details>
<summary>使用真实模型和 Web 控制台</summary>

保持 Docker 后端，在环境变量或本机 `.env` 中配置 `DEEPSEEK_API_KEY`。首次使用默认模型前，下载并校验[固定版本的分词资源](agent/context/tokenizer_manifest.json)。

运行前请将 `./workspaces/example` 换成可修改的测试项目副本。下方的 `aca run` 会调用付费模型，可能写入文件、执行命令或暂停等待审批。

```bash
python -m agent.context.tokenizer --install "$HOME/.aca/tokenizers/v41"
aca run "定位失败的测试，修复实现并保留原有测试" --workspace ./workspaces/example --strategy auto --no-memory --no-retrieval
```

示例关闭了长期记忆和知识检索，两项功能分别使用 OpenViking 和 PostgreSQL/pgvector。

运行 `aca serve`，在 [本机控制台](http://127.0.0.1:8000) 查看任务与审批。对符合恢复条件的中断任务，使用 `aca runs resume <run_id>` 显式继续。待审批的任务需要先处理原审批请求。

</details>

## 设计与实现

CLI、HTTP 服务和评测程序共用 [`Agent.run`](agent/loop.py) 和一张 [LangGraph 状态图](agent/graph/builder.py)。[条件路由](agent/graph/routing.py)依据运行状态决定下一步，运行时统一管理工具权限、执行预算与验收条件。

### 谁决定任务完成

普通编程任务默认采用 `execute` 交付模式。在有规划的执行路径中，系统先提取整项任务的验收条件，重规划时保留这些条件。提交后，[检查规划器](agent/graph/nodes/reviewer.py)将条件逐项映射到检查清单。用户确认清单后，具体命令仍须通过执行权限检查。

[验收模块](agent/graph/verification.py)逐项核验检查来源、实际执行结果和候选快照。Agent 自行运行的测试可用于诊断。验收期间如果工作区发生变化，系统保存新版本并完整重验一次，重验时再次变化则停止。

| `completion_status` | 如何解读 |
| --- | --- |
| `verified` | 当前提交通过必需的可执行检查。结论仅覆盖这些检查所验证的行为。 |
| `executed_only` | 已有部分检查通过，仍缺必需检查或审查结论。 |
| `unverified` | 没有足够证据确认交付。显式只读任务满足读取成功、工作区未变等条件时，也可在此状态下正常结束。 |

### 遇到失败时如何继续

[四种执行策略](agent/graph/strategy.py)共享相同的验收规则。默认 `legacy` 先规划，再由 Observer 依据工具结果推进当前步骤。`react` 直接根据反馈行动，`plan_execute` 每轮参考完整计划。`auto` 从 ReAct 开始，经独立评审和有效规划后，最多切换一次到计划执行模式。

[进展跟踪](agent/graph/verification_progress.py)记录文件变化、新诊断和测试结果。反复遇到同一错误或长时间没有进展时，[恢复节点](agent/graph/nodes/recovery.py)结合未解决的失败判断应继续、重试、调整方法还是重新规划。切换步骤或策略不会重置执行预算。

### 审批后文件变化，或执行中断怎么办

- **审批绑定具体操作。** [授权模块](agent/policy/approval.py)在写入前重新核对目标文件，执行命令前核对工作区和沙箱配置。若授权条件变化，旧批准失效，本次调用不执行。
- **恢复前核对执行记录。** SQLite 检查点保存流程状态，逐次调用日志记录工具执行前后的信息。已完成的调用复用记录，命令已发出但结果未知时暂停，交由人工核对。
- **限制代码执行范围。** [Docker 后端](agent/sandbox/docker.py)默认禁用网络，使用只读根文件系统和非特权用户，并限制 CPU、内存及进程数。挂载的工作区允许写入，建议使用项目副本。

### 长任务如何保留诊断信息

[上下文管理](agent/context/)按请求预算组织模型输入。较大的工具输出经过脱敏后归档，当前消息保留预览和引用。遇到长测试日志时，Agent 可用 `read_context_source` 按行或关键词回读当前运行获准访问的内容。归档用于排查问题，验收仍读取独立的检查记录。

## 回归评测

运行完整的[四个固定用例](evals/tasks/verification.yaml)。

```bash
python -m evals.runner --suite evals/tasks/verification.yaml --scripted --fail-under 1.0
```

| 用例 | 场景 | 实测终态 |
| --- | --- | --- |
| `submit-without-verification` | 直接提交错误实现 | 拒绝 · `unverified` |
| `test-then-break` | 自测通过后改坏代码 | 拒绝 · `unverified` |
| `repeated-identical-failure` | 反复提交同一个错误实现 | 拒绝 · `unverified` |
| `rejected-then-corrected-resubmit` | 被拒后修正并重新提交 | 接受 · `verified` |

本次记录来自 Windows、Python 3.14.6、本地执行后端、`legacy` 策略。**4 个用例均符合预期，其中 3 个要求系统拒绝交付。** 模型响应由脚本提供，测试命令实际执行。该结果只衡量验收流程，不衡量真实模型的编程成功率。

相关测试覆盖[候选提交与版本变化](tests/test_submission_gate.py)、[受保护的测试基线](tests/test_protected_tests.py)、[审批失效](tests/test_approval_binding.py)和[中断恢复限制](tests/test_run_recovery.py)。

## 开发与复现

- [运行时与故障恢复](docs/architecture.md) · [验收与评测](docs/evals.md) · [贡献指南](AGENTS.md)
- [OpenViking 配置](docker/openviking/README.md) · [检索阈值校准记录](docs/retrieval-calibration.md) · [Docker 沙箱边界记录](docs/sandbox-benchmark.md)

## 项目来源

VeriLoop 保留原有的 `aca` 命令和 `ACA_` 配置前缀。本项目基于 [Autonomous-AI-Coding-Agent](https://github.com/yuvrajnode/Autonomous-AI-Coding-Agent) 演进，沿用 [MIT 许可证](LICENSE)并保留原作者版权声明。本仓库的主要改动集中在提交验收、失败恢复、多策略编排、工具审批与上下文管理。
