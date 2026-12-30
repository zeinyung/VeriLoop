# 本地 OpenViking（长期记忆后端）

该服务是可选依赖。运行首页的脚本化用例无需启动它。以下命令在仓库根目录使用 PowerShell 执行，适用于独立的本地测试实例。

| 项目 | 值 |
|---|---|
| 服务端镜像 | `ghcr.io/volcengine/openviking:v0.5.2.1`（digest `sha256:7c26f9777c7632fd4b771be77471634bffb6ec8d6338b39f53deb2da1b1d34b3`，1.9 GB） |
| 派生镜像 | `aca-openviking:0.5.2.1`（374 MB 增量层，加装 `llama-cpp-python` 0.3.36 CPU wheel） |
| API 端口 | 1933 |
| embedding | `provider=local`，`bge-small-zh-v1.5-f16`（512 维 GGUF，sha256 `ab9b81d9cd329c712eee379cf0068eabe6a5e2a01d0def61535eba9384085e2c`） |
| 旧事实目录 | `viking://~/memories/aca/{projects,users}/<scope_key>/facts/mem_<32hex>.md` |
| 原生提取目录 | `viking://~/peers/aca_<scope_key>/memories/{user,feedback,project,reference}/` |
| 内置提取 | 示例配置为 `memory.extraction_enabled=true`，四类自定义模板均为 `upsert`。Agent 的原生会话提取需另行启用 |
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
Invoke-WebRequest -Uri "https://huggingface.co/CompendiumLabs/bge-small-zh-v1.5-gguf/resolve/main/bge-small-zh-v1.5-f16.gguf?download=true" -OutFile $model
```

请用 `Get-FileHash -Algorithm SHA256 $model` 对照上表核验文件摘要。

## 2. 构建并启动

```powershell
docker build -t aca-openviking:0.5.2.1 docker/openviking
docker run -d --name aca-openviking -p 127.0.0.1:1933:1933 `
  -v "${env:LOCALAPPDATA}\aca-openviking\data:/app/.openviking" `
  -e OPENVIKING_WITH_BOT=0 `
  --restart unless-stopped aca-openviking:0.5.2.1
```

就绪检查：

```powershell
curl.exe -s http://127.0.0.1:1933/ready
```

## 3. 创建探针账户与用户 key

探针使用管理密钥创建隔离账户和两个用户，会写入测试数据。只对专用测试实例执行。

```powershell
$env:ACA_OPENVIKING_ROOT_KEY = (Get-Content "$data\ov.conf" -Raw | ConvertFrom-Json).server.root_api_key
python -m scripts.probe_openviking --url http://127.0.0.1:1933
```

探针报告写入本机 `evidence/openviking/probe-latest.json`。用完后关闭该终端，在新终端使用单独的普通用户密钥。

## 4. 让 Agent 使用它

```powershell
$env:ACA_OPENVIKING_URL = "http://127.0.0.1:1933"
$env:ACA_OPENVIKING_API_KEY = "<账户或用户 key>"
$env:ACA_MEMORY_PROJECT = "my-project-id"
$env:ACA_MEMORY_RETRIEVAL_MODE = "find" # 或 search_list
# 仅在派生镜像和 VLM 提取实测通过后启用：
# $env:ACA_MEMORY_NATIVE_SESSIONS = "true"
```

`ACA_OPENVIKING_API_KEY` 必须是账户/用户 key，不是 root key；OpenViking 不可用时显式写入
返回 `retryable`，召回返回 `memory_unavailable`，不会回退到 mem0/pg/内存写入。

原生模式下显式写入返回 `queued` 和 job ID。HTTP 服务启动后台 worker；CLI 部署需要
另启 `aca memory worker`。以 `aca memory jobs` 或 `GET /api/memory/jobs/{job_id}`
观察提取结果。`queued` 仅表示来源已持久排队，`done` 表示 OpenViking 提取任务完成。

参见[运行时与故障恢复](../../docs/architecture.md)和[长期记忆实现](../../agent/memory/)。
