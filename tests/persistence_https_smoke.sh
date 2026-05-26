#!/usr/bin/env bash
set -euo pipefail

server_binary="${1:?server executable path required}"
scratch="$(mktemp -d /tmp/nocisnn-https-smoke.XXXXXX)"
port="${NOCI_SMOKE_PORT:-18443}"
token="local-smoke-scoped-token"
cleanup() {
  if [[ -n "${server_pid:-}" ]]; then
    kill "${server_pid}" >/dev/null 2>&1 || true
    wait "${server_pid}" >/dev/null 2>&1 || true
  fi
  rm -rf "${scratch}"
}
trap cleanup EXIT

openssl req -x509 -newkey rsa:2048 -nodes \
  -keyout "${scratch}/key.pem" -out "${scratch}/cert.pem" \
  -days 1 -subj "/CN=localhost" -addext "subjectAltName=DNS:localhost" \
  >/dev/null 2>&1

NOCI_DB_PATH="${scratch}/store.db" \
NOCI_BIND_ADDRESS=127.0.0.1 \
NOCI_BIND_PORT="${port}" \
NOCI_TLS_CERT_PATH="${scratch}/cert.pem" \
NOCI_TLS_KEY_PATH="${scratch}/key.pem" \
NOCI_API_TOKEN="${token}" \
"${server_binary}" >"${scratch}/server.log" 2>&1 &
server_pid="$!"

endpoint="https://localhost:${port}"
for _ in {1..30}; do
  if curl --silent --fail --cacert "${scratch}/cert.pem" --resolve "localhost:${port}:127.0.0.1" \
    -H "Authorization: Bearer ${token}" "${endpoint}/v1/state/missing/latest" >/dev/null 2>&1; then
    break
  fi
  if curl --silent --cacert "${scratch}/cert.pem" --resolve "localhost:${port}:127.0.0.1" \
    -H "Authorization: Bearer ${token}" -o /dev/null -w "%{http_code}" \
    "${endpoint}/v1/state/missing/latest" | grep -q 404; then
    break
  fi
  sleep 0.1
done

unauthorized_status="$(curl --silent --cacert "${scratch}/cert.pem" --resolve "localhost:${port}:127.0.0.1" \
  -o /dev/null -w "%{http_code}" "${endpoint}/v1/state/agent/latest")"
[[ "${unauthorized_status}" == "401" ]]

curl --silent --fail --cacert "${scratch}/cert.pem" --resolve "localhost:${port}:127.0.0.1" \
  -H "Authorization: Bearer ${token}" -H "Content-Type: application/json" \
  -d '{"id":"episode-smoke","agent_id":"agent","model_id":"model","config":{"gamma":0.99}}' \
  "${endpoint}/v1/episodes" >/dev/null

curl --silent --fail --cacert "${scratch}/cert.pem" --resolve "localhost:${port}:127.0.0.1" \
  -H "Authorization: Bearer ${token}" -H "Content-Type: application/json" \
  -X PUT -d '{"agent_id":"agent","episode":1,"step":3,"p":0.2,"global":0.1,"z":0.7,"disruption":0.1,"identity_loss":0.05,"h":[0,0,0,0,0,0,0,0],"memory":[0,0,0,0,0,0,0,0],"self":[0,0,0,0],"checkpoint_ref":"smoke"}' \
  "${endpoint}/v1/state/agent" >/dev/null

state="$(curl --silent --fail --cacert "${scratch}/cert.pem" --resolve "localhost:${port}:127.0.0.1" \
  -H "Authorization: Bearer ${token}" "${endpoint}/v1/state/agent/latest")"
grep -q '"checkpoint_ref":"smoke"' <<<"${state}"

curl --silent --fail --cacert "${scratch}/cert.pem" --resolve "localhost:${port}:127.0.0.1" \
  -H "Authorization: Bearer ${token}" -H "Content-Type: application/json" \
  -d '{"id":"logic-smoke","model_id":"turkish-7b","payload":{"problem":{"prompt":"2 + 2 kactir?"}}}' \
  "${endpoint}/v1/logic/episodes" >/dev/null

curl --silent --fail --cacert "${scratch}/cert.pem" --resolve "localhost:${port}:127.0.0.1" \
  -H "Authorization: Bearer ${token}" -H "Content-Type: application/json" \
  -d '{"episode_id":"logic-smoke","accepted":true,"failure_type":"","penalty":0,"payload":{"accepted":true,"final_answer":4}}' \
  "${endpoint}/v1/logic/attempts" >/dev/null

pending="$(curl --silent --fail --cacert "${scratch}/cert.pem" --resolve "localhost:${port}:127.0.0.1" \
  -H "Authorization: Bearer ${token}" "${endpoint}/v1/publication/pending?limit=10")"
grep -q '"final_answer":4' <<<"${pending}"

curl --silent --fail --cacert "${scratch}/cert.pem" --resolve "localhost:${port}:127.0.0.1" \
  -H "Authorization: Bearer ${token}" -H "Content-Type: application/json" \
  -d '{"attempt_ids":[1],"commit_ref":"smoke-commit"}' \
  "${endpoint}/v1/publication/ack" >/dev/null

published="$(curl --silent --fail --cacert "${scratch}/cert.pem" --resolve "localhost:${port}:127.0.0.1" \
  -H "Authorization: Bearer ${token}" "${endpoint}/v1/publication/pending?limit=10")"
grep -q '"records":\[\]' <<<"${published}"
