# Self-contained classifier runtime: no dependency on private historical images.
FROM python:3.12-slim
COPY requirements/classifier.txt /tmp/classifier-requirements.txt
RUN apt-get update && apt-get install -y --no-install-recommends git ripgrep bash ca-certificates \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 1001 agent \
    && useradd --uid 1001 --gid 1001 --create-home --shell /bin/bash agent \
    && python -m venv /opt/classifier \
    && /opt/classifier/bin/pip install --no-cache-dir --require-hashes -r /tmp/classifier-requirements.txt
COPY harbor/classifier/runtime/run_classifier.py /opt/classifier/runtime/run_classifier.py
COPY harbor/classifier/patch_reasoning.py /opt/classifier/patch_reasoning.py
RUN /opt/classifier/bin/python /opt/classifier/patch_reasoning.py \
    && printf '#!/bin/sh\nexport PATH=/opt/classifier/bin:$PATH\n' > /opt/classifier/runtime-env.sh \
    && chmod -R a+rX /opt/classifier && mkdir -p /workspace && chown agent:agent /workspace
ENV CUSTOM_AGENT_RUNTIME_ROOT=/opt/classifier \
    CUSTOM_AGENT_PYTHON=/opt/classifier/bin/python \
    CUSTOM_AGENT_RUNTIME_ENTRYPOINT=/opt/classifier/runtime/run_classifier.py \
    LLM_REASONING_EFFORT=max \
    OPENHANDS_SUPPRESS_BANNER=1
WORKDIR /workspace
CMD ["sleep", "infinity"]
