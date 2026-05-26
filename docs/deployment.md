# Persistence Deployment

The persistence service is designed for a Linux VPS while the Metal training client runs on an Apple Silicon Mac. Do not copy an SQLite file over a network mount; connect through the HTTPS API.

## Preconditions

- Rotate any root password previously shared in plaintext.
- Provision a new non-root SSH deployment key or other administrator-approved deployment channel.
- Obtain a TLS certificate for the persistence hostname.
- Generate a random API token used only by the NociSNN client and daemon.

## Server Layout

Run these steps through an authenticated administration session after credentials have been rotated:

```bash
sudo useradd --system --home /var/lib/nocisnn --shell /usr/sbin/nologin nocisnn
sudo install -d -o nocisnn -g nocisnn -m 0750 /var/lib/nocisnn
sudo install -d -o root -g nocisnn -m 0750 /etc/nocisnn/tls
sudo install -d -o root -g root -m 0755 /opt/nocisnn/bin
```

Build `noci_persistence_server` for the VPS operating system and architecture, then install it:

```bash
sudo install -o root -g root -m 0755 noci_persistence_server /opt/nocisnn/bin/
sudo install -o root -g root -m 0644 deploy/nocisnn-persistence.service /etc/systemd/system/
```

Install certificate/key files under `/etc/nocisnn/tls/`. Create `/etc/nocisnn/persistence.env` from `deploy/persistence.env.example`, setting a fresh scoped `NOCI_API_TOKEN`, and protect it:

```bash
sudo chown root:nocisnn /etc/nocisnn/persistence.env
sudo chmod 0640 /etc/nocisnn/persistence.env
sudo systemctl daemon-reload
sudo systemctl enable --now nocisnn-persistence.service
sudo systemctl status nocisnn-persistence.service
```

## Client Configuration

The Mac client needs only the HTTPS URL, scoped API token and agent identifier:

```bash
export NOCI_PERSISTENCE_URL=https://your-persistence-host:8443
export NOCI_PERSISTENCE_TOKEN='scoped-api-token'
export NOCI_AGENT_ID='local-training-agent'
./build/release/noci_train
```

Keep runtime environment files, private keys and token material outside version control.

