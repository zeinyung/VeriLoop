# 本地 OpenViking（长期记忆后端）

固定版本，升级前必须重跑 `scripts/probe_openviking.py`。

| 项目 | 值 |
|---|---|
| 服务端镜像 | `ghcr.io/volcengine/openviking:v0.5.2.1`（digest `sha256:7c26f9777c7632fd4b771be77471634bffb6ec8d6338b39f53deb2da1b1d34b3`，1.9 GB） |
| 派生镜像 | `aca-openviking:0.5.2.1`（374 MB 增量层，加装 `llama-cpp-python` 0.3.36 CPU wheel） |
| API 端口 | 1933 |
| embedding | `provider=local`，`bge-small-zh-v1.5-f16`（512 维 GGUF，sha256 `ab9b81d9cd329c712eee379cf0068eabe6a5e2a01d0def61535eba9384085e2c`） |
| 记忆目录 | `viking://~/memories/aca/{projects,users}/<scope_key>/facts/mem_<32hex>.md` |
| 内置提取 | `memory.extraction_enabled=false`（不调用 `remember`/`session.commit()` 作为事实写入口） |
| 认证 | `auth_mode=api_key` + `root_api_key`；数据请求一律用账户/用户 key，不用 root key |

## 1. 准备数据目录

宿主目录（示例）`%LOCALAPPDATA%\aca-openviking\data` 挂到容器 `/app/.openviking`：

```powershell
$data = "$env:LOCALAPPDATA\aca-openviking\data"
New-Item -ItemType Directory -Force -Path "$data\models" | Out-Null
Copy-Item docker\openviking\ov.conf.example "$data\ov.conf"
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
$env:ACA_MEMORY_BACKEND = "openviking"
$env:ACA_OPENVIKING_URL = "http://127.0.0.1:1933"
$env:ACA_OPENVIKING_API_KEY = "<探针用户 key>"
$env:ACA_MEMORY_PROJECT = "my-project-id"
```

`ACA_OPENVIKING_API_KEY` 必须是账户/用户 key，不是 root key；OpenViking 不可用时显式写入
返回 `retryable`，召回返回 `memory_unavailable`，不会回退到 mem0/pg/内存写入。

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
* 写入成功与索引就绪是两件事：`wait=false` 返回 `vector_status=queued` 与 `task_id`；
  `find` 只查向量，所以刚写完的事实可能立刻检索不到。召回因此逐条回读命中，索引未就绪时
  退化为 `ls/read` + 关键词匹配并返回 `status=index_not_ready`。
* `semantic_status` 在本部署恒为 `skipped`：没有配 VLM/LLM，语义摘要生成被跳过；这不影响
  正文与向量，但意味着**摘要类能力未验证**。
* 本机没有配置供 OpenViking 原生提取使用的 LLM。固定 v0.5.2.1 的真实发布门已经验证
  `memory.extraction_enabled=false`：session commit 后台任务完成、LLM token 为 0，探针用户的
  完整 memory 根前后无变化。事实写入完全走应用侧定址 `write`。
