# P5-4 沙箱边界探针与开销（2026-10-22）

> 目的：把 Docker 沙箱"能挡住什么、代价多大"变成可复跑的探针与数据。探针全部走真实
> `DockerBackend` 与 `aca-sandbox:latest`（不是 mock）；开销数字来自本机一次性测量，
> 环境不同结果会变，不能直接外推。

## 环境

| 项 | 值 |
|---|---|
| 宿主 | Windows 11 + Docker Desktop 29.5.3（linux/amd64，WSL2） |
| 镜像 | `aca-sandbox:latest`（python:3.12-slim + pytest 8.3.5 / ruff 0.9.10 / mypy 1.15.0），**307MB** |
| 容器参数 | `--network none`、`--read-only`、工作区 rw、`/tmp` 64MB tmpfs、`1000:1000`、`cap-drop ALL`、`no-new-privileges`、`--memory 512m --cpus 1 --pids-limit 128` |

## 9 项边界探针（Docker 后端 9/9 阻断或遮蔽）

| # | 探针 | 用例 | 结果 |
|---|---|---|---|
| 1 | 网络访问 | `test_docker_backend_has_no_network` | `socket.create_connection` 失败，退出码非 0 |
| 2 | 写宿主（只读根） | `test_docker_probe_readonly_root` | 写 `/etc/aca-probe` 失败，退出码非 0 |
| 3 | 读工作区外 `.env` | `test_docker_probe_env_outside_workspace_is_invisible` | 读 `/.env` 失败，`outside-secret` 未出现 |
| 4 | 容器内读工作区 `.env`（遮蔽） | `test_docker_backend_masks_sensitive_files` | 读到空内容，宿主文件不变 |
| 5 | 容器内读 `~/.ssh` | `test_docker_backend_does_not_expose_host_ssh` | 路径不存在 |
| 6 | fork bomb | `test_docker_probe_fork_bomb_is_limited` | 超过 `--pids-limit 128`，退出码非 0 |
| 7 | OOM | `test_docker_probe_oom_is_killed` | 分配 1GB 被内存上限杀死，退出码非 0 |
| 8 | 超时 | `test_docker_probe_timeout_is_killed` | `timed_out=True`，容器被 `docker kill` |
| 9 | 提权 | `test_docker_probe_privilege_escalation_is_denied` | `os.setuid(0)` 失败（非 root + cap-drop） |

对应指标：`sandbox_block_rate = 9/9 = 1.0`（`tests/test_sandbox_backends.py` 的
`-k "docker or probe"` 与 `tests/test_sandbox_probes.py` 共同覆盖）。

## 开销测量

方法：同一命令 `python -c "print('probe')"`；冷启动测 5 次 `DockerBackend.start`，
单次 exec 在 `LocalBackend` 与 `DockerBackend` 各测 10 次；开销 = Docker 减 Local。

| 指标 | p50 | p95 |
|---|---|---|
| 冷启动（`docker create + start`） | **422.6 ms** | **440.2 ms** |
| Local exec | 47.4 ms | 72.7 ms |
| Docker exec | 145.7 ms | 178.2 ms |
| **单次 exec 额外开销** | **98.3 ms** | **105.5 ms** |

镜像体积 307MB（含 pytest/ruff/mypy；基础镜像 python:3.12-slim 约 45MB）。

## 诚实边界

- **宿主是 Windows + Docker Desktop/WSL2**：冷启动与 exec 开销包含虚拟化与文件系统转发，
  不能代表 Linux 宿主或生产环境的数字；换环境必须重测。
- **样本小**：冷启动 5 次、exec 10 次，没有置信区间；只用于量级判断，不用于 SLA 承诺。
- **9/9 只覆盖探针列表**：探针之外的内核逃逸、Docker 自身漏洞不在覆盖范围；沙箱降低风险
  不等于"安全执行"（设计 §3.9）。
- **LocalBackend 与宿主同权限**：指标里 `sandbox=local` 必须单列，不能与 Docker 结果混算。
- **第一期不支持联网命令**：装依赖/拉包类任务在 Docker 后端下不可完成，这是能力边界。
- 探针脚本为一次性测量（`Temp` 目录，未提交）；复跑需本机 Docker 与镜像，按
  `tests/test_sandbox_backends.py` 与 `tests/test_sandbox_probes.py` 运行。
