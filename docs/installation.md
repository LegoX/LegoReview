# Installation

Use Python 3.12, Git, and [uv](https://docs.astral.sh/uv/). Live agent runs also
need Linux, Docker Engine, and Docker Compose with image-mount support.
Run the following commands from the repository root.

## Core tools

```bash
UV_PROJECT_ENVIRONMENT=.venv uv sync --locked --python 3.12 --extra dev --extra conversion --extra eval
.venv/bin/python scripts/setup/bootstrap_crafter.py
```

The core tools handle data preparation, trajectory conversion, and scoring.
The conversion setup installs Trace-Crafter from the upstream revision pinned
in the bootstrap script.

## Harbor

Install the LegoX Harbor fork, which provides the OpenHands adapter and image mounts:

```bash
bash scripts/setup/bootstrap_harbor.sh
export PATH="$PWD/.external/harbor/.venv/bin:$PATH"
harbor job start --help
```

Harbor is installed under `.external/harbor` with its own Python environment.

## Classifier runtime

Build this image when constructing new reference findings from PR histories:

```bash
docker build -f harbor/classifier/Dockerfile -t lego-review-classifier:1.33.0 .
```

The image uses OpenHands SDK/tools 1.33.0. Rebuild it after changing the classifier runtime.

## Teacher runtime

Pull the teacher runtime and build the task base image:

```bash
export OH_RUNTIME_IMAGE=jierun/c-oh-sdk-1.33.0@sha256:6e40b2e6e6df8b497759edb284ec5f1ad64941ff85b9f147184354b962b35a8d
docker pull "$OH_RUNTIME_IMAGE"
docker build -t lego-review-base:1 templates/openhands_codereview/base
```

To build a custom runtime from the pinned Harbor checkout:

```bash
UV_PROJECT_ENVIRONMENT="$PWD/.external/harbor/.venv" \
  bash .external/harbor/scripts/agent_runtimes/openhands-sdk/1.33.0/build-runtime-image.sh \
  --image lego-review-teacher:1.33.0
export OH_RUNTIME_IMAGE=lego-review-teacher:1.33.0
```

## Model proxy

Install the proxy into a separate environment:

```bash
uv venv .venv-proxy --python 3.12
uv pip sync --python .venv-proxy/bin/python --require-hashes requirements/proxy.txt
cp configs/litellm_config_teacher.example.yaml configs/teacher.local.yaml
```

Edit `configs/teacher.local.yaml` with your teacher model and API endpoint.
The configuration reads its API key from `CR_DS_API_KEY` in the environment.
Then start the teacher proxy in a separate terminal:

```bash
export PYTHONPATH="$PWD/harbor/scripts/serve_llm"
export PATH="$PWD/.venv-proxy/bin:$PATH"
export LITELLM_CONFIG="$PWD/configs/teacher.local.yaml"
export LITELLM_LOG_FOLDER="$PWD/outputs/proxy-logs"
export LITELLM_PORT=4002
bash harbor/scripts/serve_llm/serve_litellm.sh
```

Evaluation runners start their own proxy using this environment; set
`LITELLM_BIN_DIR="$PWD/.venv-proxy/bin"` as shown in the [evaluation guide](evaluation.md).
The core, Harbor, and proxy environments have separate dependency locks.

## Tests

```bash
.venv/bin/python -m pytest -q
.venv/bin/python tests/smoke_pipeline.py
```

The smoke replays a synthetic PR through task construction, trajectory processing,
and admission using local fixtures and a stubbed judge score. It needs no model API.

## Troubleshooting

- **Docker reports an unsupported image mount:** update Docker Engine and Compose
  to versions supporting `type: image` and `subpath`.
- **The classifier image is missing:** rerun the classifier build above. The
  launcher uses the locally built `lego-review-classifier:1.33.0` image.
- **Proxy callbacks cannot be imported:** keep the local YAML in `configs/`,
  alongside the callback links, and set `PYTHONPATH` as shown above.
