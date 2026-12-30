# 验收与评测

[返回首页](../README.md) · [用例定义](../evals/tasks/verification.yaml) · [运行器](../evals/runner.py)

## 固定回归

安装开发依赖，启动 Docker，在仓库根目录构建默认镜像。脚本给出模型响应，运行器负责创建工作区、调用工具并检查结论。无需模型密钥。

```bash
docker build -t aca-sandbox:latest ./sandbox
python -m evals.runner --suite evals/tasks/verification.yaml --scripted --fail-under 1.0
```

可追加 `--only test-then-break` 单独复现“自测通过后又改坏实现”。缺少 Docker 时，仅对可信固定样例使用[首页](../README.md#快速开始)中的本地模式。两个后端的隔离能力不同。

| 字段 | 含义 |
| --- | --- |
| `result` | 评测断言是否符合预期。反例要求拒绝交付，因此 `pass` 可以与 `unverified` 同时出现。 |
| `completion` | 智能体对当前交付证据的判定。 |
| `external resolved` | 独立评分器对最终工作区的判定。没有独立评分时不能据此计算真实修复率。 |

运行器默认将 JSON、Markdown 和任务工作区写入 `eval_reports/`。分享结果时保留用例、后端、模型类型、重复次数和判定条件，移除主机路径、凭据与原始输入。

## 其他验证入口

- [核心用例](../evals/tasks/core.yaml)可用 `python -m evals.runner --suite evals/tasks/core.yaml --scripted` 运行。CI 将其作为诊断，四个验收用例另设硬门槛。
- [策略对比](../evals/tasks/strategies.yaml)需要 Docker。脚本化比较只检验各角色调用、分支及终态，不推断真实模型的优劣。
- [知识检索离线夹具](../evals/tasks/knowledge/README.md)使用模拟传输，不要求真实 OpenViking 实例。
- [沙箱边界记录](sandbox-benchmark.md)和[检索校准记录](retrieval-calibration.md)来自各自列明的历史环境。复测时应单列本次环境和结果。

真实模型实验另有预算、冻结输入与授权要求，参见 [experiment.py](../evals/experiment.py)。不要把付费实验作为日常回归命令。
