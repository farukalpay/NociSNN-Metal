#!/usr/bin/env python3
"""Publish verified NociSNN Turkish logic attempts to a Hugging Face dataset."""

from __future__ import annotations

import argparse
import json
import os
import ssl
import tempfile
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path

from huggingface_hub import HfApi


DEFAULT_REPO_ID = "Lightcap/nocisnn-turkish-logic-traces"


def required_environment(name: str) -> str:
    value = os.environ.get(name, "")
    if not value:
        raise RuntimeError(f"missing required environment variable: {name}")
    return value


class PersistenceApi:
    def __init__(self, base_url: str, token: str, ca_certificate: str | None) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.context = ssl.create_default_context(cafile=ca_certificate) if ca_certificate else ssl.create_default_context()

    def request(self, method: str, path: str, body: dict | None = None) -> dict:
        data = None if body is None else json.dumps(body).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}{path}",
            data=data,
            method=method,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": "application/json",
            },
        )
        with urllib.request.urlopen(request, context=self.context, timeout=30) as response:
            payload = response.read().decode("utf-8")
        return json.loads(payload) if payload else {}

    def pending(self, limit: int) -> list[dict]:
        return self.request("GET", f"/v1/publication/pending?limit={limit}").get("records", [])

    def acknowledge(self, attempt_ids: list[int], commit_ref: str) -> None:
        self.request("POST", "/v1/publication/ack", {"attempt_ids": attempt_ids, "commit_ref": commit_ref})


class Publisher:
    def __init__(self, api: HfApi, repo_id: str, persistence: PersistenceApi, dataset_card: Path) -> None:
        self.api = api
        self.repo_id = repo_id
        self.persistence = persistence
        self.dataset_card = dataset_card

    def bootstrap(self) -> None:
        self.api.create_repo(repo_id=self.repo_id, repo_type="dataset", private=False, exist_ok=True)
        self.api.upload_file(
            path_or_fileobj=str(self.dataset_card),
            path_in_repo="README.md",
            repo_id=self.repo_id,
            repo_type="dataset",
            commit_message="Initialize NociSNN Turkish logic dataset card",
        )

    @staticmethod
    def normalize_record(record: dict) -> dict:
        payload = record.get("payload", {})
        problem = payload.get("problem") or {}
        verification = payload.get("verification") or {}
        flags = verification.get("flags") or {}
        observation = verification.get("observation") or {}
        noci = payload.get("noci") or {}
        before = noci.get("before") or {}
        after = noci.get("after") or {}
        step = payload.get("step")
        raw_output = payload.get("raw_output")
        return {
            "publication_attempt_id": int(record.get("id", 0)),
            "queued_at": str(record.get("created_at", "")),
            "episode_id": str(payload.get("episode_id", "")),
            "model_id": str(payload.get("model_id", "")),
            "problem_id": str(problem.get("problem_id", "")),
            "problem_type": str(problem.get("problem_type", "")),
            "problem_prompt": str(problem.get("prompt", "")),
            "expected_answer": float(problem.get("expected_answer", 0.0)),
            "selected_strategy": str(payload.get("selected_strategy", "")),
            "attempt_index": int(payload.get("attempt_index", 0)),
            "step_json": "" if step is None else json.dumps(step, ensure_ascii=False, separators=(",", ":")),
            "raw_output": "" if raw_output is None else str(raw_output),
            "schema_valid": bool(flags.get("schema_valid", False)),
            "linked": bool(flags.get("linked", False)),
            "repeat": bool(flags.get("repeat", False)),
            "drift": bool(flags.get("drift", False)),
            "contradiction": bool(flags.get("contradiction", False)),
            "check_passed": bool(flags.get("check_passed", False)),
            "final_correct": bool(flags.get("final_correct", False)),
            "accepted": bool(flags.get("accepted", False)),
            "completed": bool(flags.get("completed", False)),
            "task_reward": float(observation.get("task_reward", 0.0)),
            "nociceptive": float(observation.get("nociceptive", 0.0)),
            "disruption": float(observation.get("disruption", 0.0)),
            "identity_loss": float(observation.get("identity_loss", 0.0)),
            "continuity": float(observation.get("continuity", 0.0)),
            "action": int(noci.get("action", 0)),
            "objective_reward": float(noci.get("objective_reward", 0.0)),
            "p_before": float(before.get("p", 0.0)),
            "d_before": float(before.get("D", 0.0)),
            "l_before": float(before.get("L", 0.0)),
            "z_before": float(before.get("z", 0.0)),
            "p_after": float(after.get("p", 0.0)),
            "d_after": float(after.get("D", 0.0)),
            "l_after": float(after.get("L", 0.0)),
            "z_after": float(after.get("z", 0.0)),
        }

    def publish_pending(self, limit: int) -> int:
        records = self.persistence.pending(limit)
        if not records:
            return 0
        timestamp = datetime.now(timezone.utc)
        path_in_repo = (
            f"data/{timestamp:%Y-%m-%d}/attempts-{timestamp:%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}.jsonl"
        )
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", encoding="utf-8", delete=False) as handle:
            temporary_path = Path(handle.name)
            for record in records:
                handle.write(json.dumps(self.normalize_record(record), ensure_ascii=False, separators=(",", ":")) + "\n")
        try:
            commit = self.api.upload_file(
                path_or_fileobj=str(temporary_path),
                path_in_repo=path_in_repo,
                repo_id=self.repo_id,
                repo_type="dataset",
                commit_message=f"Append {len(records)} Turkish logic attempts",
            )
        finally:
            temporary_path.unlink(missing_ok=True)
        commit_ref = getattr(commit, "oid", None) or getattr(commit, "commit_url", None) or str(commit)
        self.persistence.acknowledge([int(record["id"]) for record in records], commit_ref)
        return len(records)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap", action="store_true", help="Create the public dataset and upload its README.")
    parser.add_argument("--publish", action="store_true", help="Publish pending attempts.")
    parser.add_argument("--limit", type=int, default=500)
    arguments = parser.parse_args()
    if not arguments.bootstrap and not arguments.publish:
        parser.error("select --bootstrap and/or --publish")

    token = required_environment("HF_TOKEN")
    repo_id = os.environ.get("NOCI_HF_DATASET_REPO", DEFAULT_REPO_ID)
    persistence = PersistenceApi(
        required_environment("NOCI_PERSISTENCE_URL"),
        required_environment("NOCI_PERSISTENCE_TOKEN"),
        os.environ.get("NOCI_TLS_CA_CERT_PATH") or None,
    )
    card = Path(os.environ.get("NOCI_DATASET_CARD_PATH", "/opt/nocisnn/share/dataset/README.md"))
    publisher = Publisher(HfApi(token=token), repo_id, persistence, card)
    if arguments.bootstrap:
        publisher.bootstrap()
    if arguments.publish:
        count = publisher.publish_pending(arguments.limit)
        print(f"published_attempts={count}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
