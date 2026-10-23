FROM python:3.12-slim

# 只装执行与验证所需的最小工具集；镜像构建后本地缓存，运行期不再拉包。
RUN pip install --no-cache-dir pytest==8.3.5 ruff==0.9.10 mypy==1.15.0

WORKDIR /workspace
