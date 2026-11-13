# 本地 OpenViking（长期记忆后端）

固定版本，升级前必须重跑 `scripts/probe_openviking.py`。

| 项目 | 值 |
|---|---|
| 服务端镜像 | `ghcr.io/volcengine/openviking:v0.5.2.1`（digest `sha256:7c26f9777c7632fd4b771be77471634bffb6ec8d6338b39f53deb2da1b1d34b3`，1.9 GB） |
| 派生镜像 | `aca-openviking:0.5.2.1`（374 MB 增量层，加装 `llama-cpp-python` 0.3.36 CPU wheel） |
| API 端口 | 1933 |
| embedding | `provider=local`，`bge-small-zh-v1.5-f16`（512 维 GGUF，sha256 `ab9b81d9cd329c712eee379cf0068eabe6a5e2a01d0def61535eba9384085e2c`） |
| 旧事实目录 | `viking://~/memories/aca/{projects,users}/<scope_key>/facts/mem_<32hex>.md` |
| 原生提取目录 | `viking://~/peers/aca_<scope_key>/memories/{user,feedback,project,reference}/` |
| 内置提取 | 示例配置为 `memory.extraction_enabled=true`，四类自定义模板均为 `upsert`；现有运行实例仍为 `false` |
| 认证 | `auth_mode=api_key` + `root_api_key`；数据请求一律用账户/用户 key，不用 root key |

## 1. 准备数据目录

宿主目录（示例）`%LOCALAPPDATA%\aca-openviking\data` 挂到容器 `/app/.openviking`：

```powershell
$data = "$env:LOCALAPPDATA\aca-openviking\data"
New-Item -ItemType Directory -Force -Path "$data\models" | Out-Null
Copy-Item docker\openviking\ov.conf.example "$data\ov.conf"
# 还需填入 vlm.api_base、vlm.model、vlm.api_key；占位值不能用于提取。
# 把 root_api_key 换成随机值：
$key = -join ((48..57) + (65..90) + (97..122) | Get-Random -Count 48 | ForEach-Object { [char]$_ })
(Get-Content "$data\ov.conf" -Raw).Replace('REPLACE_WITH_A_LONG_RANDOM_ROOT_KEY', $key) |
  Set-Content "$data\ov.conf" -Encoding utf8 -NoNewline
```

容器内默认不从 HuggingFace 下载模型，需要宿主先放好 GGUF：

```powershell
$model = "$data\models\bge-small-zh-v1.5-f16.gguf"
Invoke-WebRequest -Uri "https://hf-mirror.com/CompendiumLabs/bge-small-zh-v1.5-gguf/resolve/main/bge-small-zh-v1.5-f16.gguf?download=true" -OutFile $model
```

（`huggingface.co` 在当前网络不可达，使用镜像；模型 sha256 见本目录 `model.sha256`。）

## 2. 构建并启动

```powershell
docker build -t aca-openviking:0.5.2.1 docker/openviking
docker run -d --name aca-openviking -p 1933:1933 `
  -v "${env:LOCALAPPDATA}\aca-openviking\data:/app/.openviking" `
  -e OPENVIKING_WITH_BOT=0 `
  --restart unless-stopped aca-openviking:0.5.2.1
```

就绪检查：

```powershell
curl.exe -s http://127.0.0.1:1933/ready
```

## 3. 创建探针账户与用户 key

用 root key 建隔离账户与两个用户，探针脚本会自己做这一步：

```powershell
$env:ACA_OPENVIKING_ROOT_KEY = "<ov.conf 里的 root_api_key>"
aca.venv\Scripts\python.exe scripts\probe_openviking.py --url http://127.0.0.1:1933
```

证据写到 `evidence/openviking/probe-latest.json`。

## 4. 让 Agent 使用它

```powershell
$env:ACA_OPENVIKING_URL = "http://127.0.0.1:1933"
$env:ACA_OPENVIKING_API_KEY = "<探针用户 key>"
$env:ACA_MEMORY_PROJECT = "my-project-id"
$env:ACA_MEMORY_RETRIEVAL_MODE = "find" # 或 search_list
# 仅在派生镜像和 VLM 提取实测通过后启用：
$env:ACA_MEMORY_NATIVE_SESSIONS = "true"
```

`ACA_OPENVIKING_API_KEY` 必须是账户/用户 key，不是 root key；OpenViking 不可用时显式写入
返回 `retryable`，召回返回 `memory_unavailable`，不会回退到 mem0/pg/内存写入。

原生模式下显式写入返回 `queued` 和 job ID。HTTP 服务启动后台 worker；CLI 部署需要
另启 `aca memory worker`。以 `aca memory jobs` 或 `GET /api/memory/jobs/{job_id}`
观察提取结果。`queued` 仅表示来源已持久排队，`done` 表示 OpenViking 提取任务完成。
四类模板及写前结构校验位于派生镜像；与既有定址写模式的差异见
`docs/long-term-memory-write-architecture.md`。

## 5. 实测结果（v0.5.2.1，本机 Docker Desktop）

探针 `scripts/probe_openviking.py` 10 个步骤全部通过，证据 `evidence/openviking/probe-0.5.2.1.json`：

| 步骤 | 结果 | 实测值 |
|---|---|---|
| 1 ready | PASS | `GET /ready` 200，17 ms |
| 2 定址写 + 回读 | PASS | `~` 写作，回读 id/version/正文一致，901 ms（首次请求含模型加载，冷启动约 24 s） |
| 3 覆盖更新 | PASS | 同 URI 覆盖后回读 `version=2`，1094 ms |
| 4 `mode=create` 语义 | PASS | 第二次 create **成功并覆盖**，无 409 → 非排他 |
| 5 `find` 召回 + 回读 | PASS | 命中 3 条，目标命中 `target_hit=true`，命中 URI 形如 `viking://user/probe-a/...` |
| 6 跨用户定址 | PASS | 另一用户读同一路径 → `403 PERMISSION_DENIED` |
| 7 索引异步状态 | PASS | `wait=False` → `vector_status=queued` + `task_id`；`reindex` 后 `rebuilt_records=1` |
| 8 删除 + 校验 | PASS | `rm` 后回读 `NOT_FOUND`、不再出现在 `ls` |
| 8b 删除重放 | PASS | 重复 `rm` 幂等，`estimated_deleted_count=0` |
| 9 extraction 开关 | PASS（仅配置证据） | `ov.conf` 中 `memory.extraction_enabled=false`；运行时未实测（见下） |

真实集成用例 `tests/test_memory_openviking_integration.py`（4 passed）：写读改删、项目隔离、
`find` 召回、跨用户隔离。

## 6. 已知边界（实测，不是推测）

* 单文件 `POST /api/v1/content/write` 的 `mode=create` 在 0.5.2.1 被服务端规范化为
  `replace`，**不是排他创建**；应用侧只能用“先查存在 + 唯一 UUID + 单写者凭据”保证不覆盖。
* 写入成功与索引就绪是两件事：`wait=false` 返回 `vector_status=queued` 与 `task_id`。
  生产事实写入使用 `wait=true`，正文回读一致且 `vector_status=complete` 才返回 `done`；
  无法确认时按原 operation 修复索引，不使用 `ls/read` 作为召回兜底。
* `semantic_status` 在本部署恒为 `skipped`：没有配 VLM/LLM，语义摘要生成被跳过；这不影响
  正文与向量，但意味着**摘要类能力未验证**。
* 固定版本源码支持 `search(mode="list")`、`target_uri` 和 `level=2`。该路径只有在服务端
  配置可用 Reranker 时才重排；本仓库示例 `ov.conf` **没有 rerank 配置**，因此按现有配置
  选择 `search_list` 仍只使用向量排序。默认继续使用 `find`。
* 当前运行实例没有配置供 OpenViking 原生提取使用的 LLM。固定 v0.5.2.1 的真实发布门已经验证
  `memory.extraction_enabled=false`：session commit 后台任务完成、LLM token 为 0，探针用户的
  完整 memory 根前后无变化。该结果属于迁移前运行实例。2026-11-10 已在 Docker
  构建 `aca-openviking:native-test`，并在隔离容器中验证四类 schema 均能被固定版本
  解析为 peer-enabled `upsert`，写前 guard 调用位于首次 upsert 之前。随后用
  `deepseek-flash` 实测四类提取、重复无新增、项目事实更正至版本 2、项目内召回和
  跨项目隔离。证据见 `evidence/openviking/native-session-smoke-2026-11-10.json`。
  这只是小规模合成样例；当前 1933 端口容器仍关闭提取，旧事实迁移、来源真实性和
  语义原子性尚需验证，因此暂不默认启用 `ACA_MEMORY_NATIVE_SESSIONS`。
