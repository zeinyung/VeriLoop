# OpenViking 服务端镜像（固定版本 + 本地 512 维 embedding）
#
# 基础镜像固定到探针验证过的 tag；`local-embed` 需要的 `llama-cpp-python` 用官方预编译
# CPU wheel 安装，避免在容器里现编编译器链路。GGUF 模型由宿主预先放到挂载目录，
# 容器启动时不联网。
#
# 构建：docker build -t aca-openviking:0.5.2.1 docker/openviking
# 运行与验证见 docker/openviking/README.md

FROM ghcr.io/volcengine/openviking:v0.5.2.1

USER root

ARG LLAMA_CPP_WHEEL=https://github.com/abetlen/llama-cpp-python/releases/download/v0.3.36/llama_cpp_python-0.3.36-py3-none-manylinux2014_x86_64.manylinux_2_17_x86_64.whl

# 镜像自带的 /app/.venv 由 uv 构建，没有 pip；先补 pip 再装到同一个解释器里，
# 否则装进系统 python 也不会被 openviking-server 使用。
RUN /app/.venv/bin/python -m ensurepip --upgrade \
 && /app/.venv/bin/python -m pip install --no-cache-dir --no-warn-script-location \
      "${LLAMA_CPP_WHEEL}" \
 && /app/.venv/bin/python -c "import llama_cpp; print('llama_cpp ok')"

COPY aca_atomic_guard.py /app/aca_atomic_guard.py
COPY patch_memory_updater.py /tmp/patch_memory_updater.py
COPY memory_templates/ /app/aca-memory-templates/
RUN PYTHONPATH=/app /app/.venv/bin/python /tmp/patch_memory_updater.py \
 && PYTHONPATH=/app /app/.venv/bin/python -m py_compile /app/aca_atomic_guard.py

ENV PYTHONPATH=/app

ENV OPENVIKING_CONFIG_FILE=/app/.openviking/ov.conf
