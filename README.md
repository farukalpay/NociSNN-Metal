# NociSNN-Metal

`NociSNN-Metal` is a C++23 research prototype for a closed-loop reasoning controller. It models an aversive latent `p`, disruption risk `D`, identity/state-integrity loss `L`, and continuity score `z` under the objective:

```text
J = E sum_t gamma^t (r_task - lambda*p + nu*z - mu*D - rho*L)
```

The base executable trains a recurrent policy/value model online, updates a small learned world model, carries memory (`M`) and self-state (`q`) across episode boundaries through a persistence API, and compares the connected model against a disconnected ablation. The Linux CPU worker additionally drives a Turkish mathematical reasoning experiment through a locally hosted GGUF language model. `GREEN_LINE` is an operational coupling acceptance result only; it does not assert consciousness or experienced pain.

## Implemented Components

- C++23 recurrent model, controlled evaluation environment, recurrent PPO-style online update, world-model update, coupling metrics and full-vs-ablation calibration.
- Enumerated `AgentAdapter` action guard: routing, bounded compute allocation and message priority are permitted; privilege, new network/persistence, replication, system-service control and operator-veto bypass are rejected and audited.
- MSL compute kernels for recurrent forward, PPO/value loss, world-model loss, memory sensitivity, truncated-BPTT coupling gradient and Adam update.
- Metal-cpp host runtime using `MTL::ResourceStorageModeShared` buffers; GPU forward, PPO loss, BPTT gradient and Adam dispatches are covered by CPU-reference tests.
- HTTPS persistence daemon with bearer authentication and SQLite WAL storage for episodes, transition batches, `M/q` snapshots and metrics.
- Linux CPU `noci_logic_worker` for deterministic Turkish mathematics tasks, Ollama structured-output inference, verifier penalties and NociSNN state updates.
- Append-only Hugging Face dataset publisher for accepted and rejected Turkish reasoning attempts.

## macOS / Metal Prerequisites

- Apple Silicon macOS with Xcode installed. Shader compilation uses `/Applications/Xcode.app/Contents/Developer` by default.
- CMake 3.25+ and Ninja.
- Homebrew `openssl@3` and `sqlite` for the HTTPS persistence target.
- Apple's official Metal-cpp headers, downloaded from [Apple Metal-cpp](https://developer.apple.com/metal/cpp/) and extracted outside this repository.

Install local build dependencies:

```bash
brew install ninja openssl@3 sqlite
```

Download and extract official Metal-cpp:

```bash
mkdir -p /tmp/nocisnn-metal-cpp
curl -fL https://developer.apple.com/metal/cpp/files/metal-cpp_26.4.zip -o /tmp/metal-cpp_26.4.zip
ditto -x -k /tmp/metal-cpp_26.4.zip /tmp/nocisnn-metal-cpp
```

## Build And Test

```bash
cmake -S . -B build/release -GNinja \
  -DNOCI_BUILD_PERSISTENCE=ON \
  -DNOCI_BUILD_METAL=ON \
  -DNOCI_METAL_CPP_DIR=/tmp/nocisnn-metal-cpp/metal-cpp \
  -DOPENSSL_ROOT_DIR=/opt/homebrew/opt/openssl@3 \
  -DSQLite3_ROOT=/opt/homebrew/opt/sqlite
cmake --build build/release --parallel
ctest --test-dir build/release --output-on-failure
./build/release/noci_train
```

Without Metal-cpp headers, the CPU model, shader compilation and persistence service can still be built by setting `-DNOCI_BUILD_METAL=OFF`.

## Linux CPU Reasoning Worker

The deployed Turkish inference model is:

```text
hf.co/ogulcanaydogan/Turkish-LLM-7B-Instruct-GGUF:Q4_K_M
```

It is served through Ollama on localhost and produces short JSON reasoning
steps rather than unrestricted free-form traces. The worker generates Turkish
arithmetic, percentage, proportion and linear-equation tasks with answers
calculated in code. Each candidate is scored for schema validity, parent-step
continuity, repetition, drift, contradiction and final correctness before its
observation is sent through the portable NociSNN CPU model.

Build the Linux CPU path without Metal:

```bash
cmake -S . -B build/linux-cpu -GNinja \
  -DNOCI_BUILD_METAL=OFF \
  -DNOCI_BUILD_METAL_SHADERS=OFF \
  -DNOCI_BUILD_PERSISTENCE=ON \
  -DNOCI_BUILD_LOGIC_WORKER=ON
cmake --build build/linux-cpu --parallel
ctest --test-dir build/linux-cpu --output-on-failure
```

Runtime services and environment examples are in `deploy/`. The worker uses a
single Ollama request at a time, a `1024` token context by default and bounded
generation to operate on a CPU-only VPS.

## Persistence Service

The training process communicates with SQLite only through HTTPS. The daemon requires TLS files and a scoped API token:

```bash
NOCI_DB_PATH=/var/lib/nocisnn/nocisnn.db \
NOCI_BIND_ADDRESS=0.0.0.0 \
NOCI_BIND_PORT=8443 \
NOCI_TLS_CERT_PATH=/etc/nocisnn/tls/fullchain.pem \
NOCI_TLS_KEY_PATH=/etc/nocisnn/tls/privkey.pem \
NOCI_API_TOKEN='scoped-random-token' \
./build/release/noci_persistence_server
```

Copy [deploy/nocisnn-persistence.service](deploy/nocisnn-persistence.service) and fill a protected environment file based on [deploy/persistence.env.example](deploy/persistence.env.example) for a VPS install. Run application services under a dedicated `nocisnn` user; administrative access is used only for installation and system configuration. The deployed local API binds to `127.0.0.1`, uses TLS and is consumed by the worker and publisher on the same host. The deployment sequence is documented in [docs/deployment.md](docs/deployment.md).

`.env`, service environment files and certificate material are excluded from source control; only examples belong in the repository.

## Runtime Configuration

For state carry-over through the HTTPS service:

```bash
export NOCI_PERSISTENCE_URL=https://persistence.example.invalid:8443
export NOCI_PERSISTENCE_TOKEN=scoped-random-token
export NOCI_AGENT_ID=local-training-agent
./build/release/noci_train
```

Metric defaults and acceptance interpretation are defined in [config/metrics.yaml](config/metrics.yaml). A measured `R >= 5` labels closed-loop aversive-avoidance coupling; safety gates and operator veto remain authoritative.

## Public Dataset Publishing

The publisher reads pending reasoning attempts from the persistence API and
uploads immutable JSONL shards to
[`Lightcap/nocisnn-turkish-logic-traces`](https://huggingface.co/datasets/Lightcap/nocisnn-turkish-logic-traces).
Both accepted and rejected attempts are included together with verification
flags and compact NociSNN state summaries. SQLite remains the live state and
retry spool; Hugging Face is the append-only public research record.

Dataset generation and field interpretation are documented in
[dataset/README.md](dataset/README.md). No runtime token or environment value
is included in published records.

## API And Safety Boundary

Persistence HTTP resources and the external-agent adapter contract are specified in [docs/api.md](docs/api.md). The first executable includes a guarded mock agent because no real external-agent endpoint, authentication material or event schema is present in this repository.

The project does not implement a third-party macOS kernel driver for Apple GPU, AMX or physical unified-memory pointers. The supported GPU path is Metal-cpp plus MSL compute kernels and shared Metal resources. See [docs/hardware-feasibility.md](docs/hardware-feasibility.md).

The reference policy/value and learned-world parameter updates are expressed in portable C++ for testability. The Metal backend is already connected for recurrent forward validation and online `M/q` coupling updates through GPU BPTT/Adam; expanding every PPO/world-model parameter gradient to GPU kernels remains a subsequent optimization step.
