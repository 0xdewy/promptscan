FROM python:3.12-slim

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/opt/promptscan/hf

WORKDIR /tmp/src
COPY pyproject.toml README.md ./
COPY promptscan ./promptscan

RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir . \
    && python -c "from promptscan import Classifier; Classifier.load()" \
    && chmod -R a+rX /opt/promptscan/hf \
    && rm -rf /tmp/src

ENV HF_HUB_OFFLINE=1
WORKDIR /work

ENTRYPOINT ["promptscan"]
CMD ["."]
