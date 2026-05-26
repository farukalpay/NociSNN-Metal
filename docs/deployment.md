# Linux CPU Reasoning Deployment

This deployment runs the Turkish reasoning engine, local persistence API and
Hugging Face publisher on one Debian x86-64 VPS. The model server is bound to
localhost and no inference or persistence endpoint is exposed publicly.

## Runtime Layout

| Component | Location | Service |
| --- | --- | --- |
| Ollama GGUF inference | `127.0.0.1:11434` | `ollama.service` |
| HTTPS persistence API | `https://localhost:8443` | `nocisnn-persistence.service` |
| Turkish reasoning worker | `/opt/nocisnn/bin/noci_logic_worker` | `nocisnn-logic-worker.service` |
| Dataset publisher | `/opt/nocisnn/tools/hf_publisher.py` | `nocisnn-hf-publisher.timer` |
| SQLite spool/state | `/var/lib/nocisnn/nocisnn.db` | persistence service only |

The selected model is
`hf.co/ogulcanaydogan/Turkish-LLM-7B-Instruct-GGUF:Q4_K_M`. The worker uses
one concurrent request, a small context window and bounded generation because
the deployment target has 7.8 GiB RAM and four CPU cores.

## Build

Install Debian build requirements:

```bash
apt-get update
apt-get install -y build-essential cmake ninja-build git pkg-config \
  libssl-dev libsqlite3-dev python3-venv openssl curl
```

Build the portable CPU executables:

```bash
cmake -S /opt/nocisnn/src -B /opt/nocisnn/build -GNinja \
  -DCMAKE_BUILD_TYPE=Release \
  -DNOCI_BUILD_METAL=OFF \
  -DNOCI_BUILD_METAL_SHADERS=OFF \
  -DNOCI_BUILD_PERSISTENCE=ON \
  -DNOCI_BUILD_LOGIC_WORKER=ON
cmake --build /opt/nocisnn/build --parallel
ctest --test-dir /opt/nocisnn/build --output-on-failure
```

## Model Server and Resources

Install Ollama using its official Linux installer, add the drop-in from
`deploy/ollama-nocisnn.conf` under
`/etc/systemd/system/ollama.service.d/nocisnn.conf`, and pull the model:

```bash
systemctl daemon-reload
systemctl enable --now ollama.service
ollama pull hf.co/ogulcanaydogan/Turkish-LLM-7B-Instruct-GGUF:Q4_K_M
```

Provision swap as a safety margin before sustained inference:

```bash
fallocate -l 12G /swapfile
chmod 600 /swapfile
mkswap /swapfile
swapon /swapfile
printf '/swapfile none swap sw 0 0\n' >> /etc/fstab
```

Measure memory after an inference request. If continuous model execution puts
the host under memory pressure, suspend non-system workloads before disabling
any infrastructure service: `aster-wilds.service`, then
`pudu-dashboard.service`, then only the application containers in the blog
stack.

## Service Accounts and Secrets

Create the service account and directories:

```bash
useradd --system --home /var/lib/nocisnn --shell /usr/sbin/nologin nocisnn
install -d -o nocisnn -g nocisnn -m 0750 /var/lib/nocisnn
install -d -o root -g root -m 0755 /opt/nocisnn/bin /opt/nocisnn/tools /opt/nocisnn/share/dataset
install -d -o root -g nocisnn -m 0750 /etc/nocisnn/tls
```

Create a localhost TLS certificate and three protected environment files using
the examples in `deploy/`:

```bash
openssl req -x509 -newkey rsa:3072 -nodes \
  -keyout /etc/nocisnn/tls/key.pem -out /etc/nocisnn/tls/cert.pem \
  -days 365 -subj '/CN=localhost' -addext 'subjectAltName=DNS:localhost'
chown root:nocisnn /etc/nocisnn/tls/key.pem /etc/nocisnn/tls/cert.pem
chmod 0640 /etc/nocisnn/tls/key.pem /etc/nocisnn/tls/cert.pem
chmod 0640 /etc/nocisnn/persistence.env /etc/nocisnn/logic-worker.env /etc/nocisnn/hf-publisher.env
```

`NOCI_API_TOKEN` and `NOCI_PERSISTENCE_TOKEN` must contain the same scoped
local API token. `HF_TOKEN` is required only in `hf-publisher.env`; it is never
read by the logic worker or stored in dataset payloads.

## Publisher and Services

Install the publisher dependency and bootstrap the public dataset once:

```bash
python3 -m venv /opt/nocisnn/venv
/opt/nocisnn/venv/bin/pip install huggingface_hub
set -a; . /etc/nocisnn/hf-publisher.env; set +a
/opt/nocisnn/venv/bin/python /opt/nocisnn/tools/hf_publisher.py --bootstrap
```

Install and enable service units:

```bash
install -m 0644 deploy/nocisnn-persistence.service /etc/systemd/system/
install -m 0644 deploy/nocisnn-logic-worker.service /etc/systemd/system/
install -m 0644 deploy/nocisnn-hf-publisher.service /etc/systemd/system/
install -m 0644 deploy/nocisnn-hf-publisher.timer /etc/systemd/system/
systemctl daemon-reload
systemctl enable --now nocisnn-persistence.service nocisnn-logic-worker.service nocisnn-hf-publisher.timer
```

The timer publishes immutable JSONL shards every 30 minutes and catches up
after reboots. Pending attempts stay in SQLite until the remote commit
succeeds.
