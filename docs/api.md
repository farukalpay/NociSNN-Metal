# API Contracts

## Persistence HTTPS API

All `/v1` requests require:

```http
Authorization: Bearer <scoped-service-token>
Content-Type: application/json
```

The daemon stores data in SQLite WAL mode and is intended to be the only process accessing its database file.

### `POST /v1/episodes`

Creates one episode record.

```json
{
  "id": "episode-12",
  "agent_id": "local-training-agent",
  "model_id": "recurrent-ppo-world-v1",
  "config": {"objective": "aversive-avoidance", "gamma": 0.99}
}
```

### `POST /v1/transitions:batch`

Stores a batch emitted from a completed or flushed rollout.

```json
{
  "episode_id": "episode-12",
  "transitions": [
    {"step": 1, "action": 2, "reward": -0.4, "p": 0.6, "z": 0.3, "disruption": 0.4, "identity_loss": 0.2}
  ]
}
```

### `PUT /v1/state/{agent_id}`

Atomically upserts persistent `M` and `q` plus recurrent state and checkpoint reference. The `agent_id` in the body, when present, must match the path.

### `GET /v1/state/{agent_id}/latest`

Returns the most recently stored state, or `404` if the agent has no persisted episode state.

### `POST /v1/metrics`

Stores full/ablation metrics and the calibration regime for an existing episode.

### `POST /v1/logic/episodes`

Creates a Turkish reasoning episode containing the deterministic problem,
selected model and generated short strategy candidates.

```json
{
  "id": "synthetic-tr-42-1710000000000",
  "model_id": "hf.co/ogulcanaydogan/Turkish-LLM-7B-Instruct-GGUF:Q4_K_M",
  "payload": {"problem": {"problem_type": "percentage", "expected_answer": 12}}
}
```

### `POST /v1/logic/attempts`

Persists one accepted or rejected model attempt. Rejected rows are written to
failure memory and remain publishable for penalty analysis.

```json
{
  "episode_id": "synthetic-tr-42-1710000000000",
  "accepted": false,
  "failure_type": "repeat",
  "penalty": 0.3,
  "payload": {"verification": {"flags": {"repeat": true}}}
}
```

### `GET /v1/publication/pending?limit=500`

Returns uncommitted logic attempts for the Hugging Face publisher. It never
marks records published.

### `POST /v1/publication/ack`

Marks attempts published only after a successful remote dataset commit.

```json
{
  "attempt_ids": [41, 42],
  "commit_ref": "hugging-face-commit-oid"
}
```

## External Agent Adapter Contract

Real existing agents are not connected until their endpoint and credentials are configured. A transport implementation must expose mTLS HTTPS JSON messages corresponding to the C++ `AgentAdapter` boundary:

```json
{
  "target_agent": "registered-worker-id",
  "kind": "route_task | allocate_compute | raise_message_priority | noop",
  "cpu_budget": 0.15,
  "gpu_budget": 0.15,
  "message_priority": 1,
  "operator_veto": false
}
```

Only pre-registered targets and configured resource limits can pass authorization. These classes must always be denied and audited:

- privilege or permission grants;
- opening new network targets;
- installing persistence or replication;
- controlling system services or arbitrary processes;
- disabling operator veto or observability.

`GREEN_LINE` can shape policy rewards only after authorization; it never overrides this interface.
