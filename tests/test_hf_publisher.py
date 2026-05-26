#!/usr/bin/env python3

import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path


fake_hub = types.ModuleType("huggingface_hub")
fake_hub.HfApi = object
sys.modules["huggingface_hub"] = fake_hub
spec = importlib.util.spec_from_file_location("hf_publisher", Path(__file__).parents[1] / "tools" / "hf_publisher.py")
publisher_module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
spec.loader.exec_module(publisher_module)


class FakeApi:
    def __init__(self):
        self.created = []
        self.uploads = []

    def create_repo(self, **kwargs):
        self.created.append(kwargs)

    def upload_file(self, **kwargs):
        content = Path(kwargs["path_or_fileobj"]).read_text(encoding="utf-8")
        self.uploads.append((kwargs, content))
        return types.SimpleNamespace(oid="commit-abc")


class FakePersistence:
    def __init__(self):
        self.ack = None

    def pending(self, limit):
        self.limit = limit
        return [{
            "id": 7,
            "created_at": "2026-05-26 18:00:00",
            "payload": {
                "episode_id": "ep-7",
                "problem": {"expected_answer": 4, "problem_type": "addition"},
                "step": None,
                "raw_output": "not-json",
                "verification": {"flags": {"accepted": False, "repeat": True}},
            },
        }]

    def acknowledge(self, ids, commit_ref):
        self.ack = (ids, commit_ref)


class PublisherTest(unittest.TestCase):
    def test_bootstrap_and_append_only_publication(self):
        api = FakeApi()
        persistence = FakePersistence()
        with tempfile.TemporaryDirectory() as directory:
            card = Path(directory) / "README.md"
            card.write_text("# Dataset\n", encoding="utf-8")
            publisher = publisher_module.Publisher(api, "Lightcap/test-data", persistence, card)
            publisher.bootstrap()
            self.assertEqual(api.created[0]["repo_type"], "dataset")
            self.assertFalse(api.created[0]["private"])
            self.assertEqual(publisher.publish_pending(100), 1)
        self.assertEqual(persistence.ack, ([7], "commit-abc"))
        data_upload = api.uploads[-1]
        self.assertTrue(data_upload[0]["path_in_repo"].startswith("data/"))
        row = json.loads(data_upload[1])
        self.assertEqual(row["publication_attempt_id"], 7)
        self.assertFalse(row["accepted"])
        self.assertIsInstance(row["step_json"], str)
        self.assertIsInstance(row["raw_output"], str)
        self.assertTrue(row["repeat"])


if __name__ == "__main__":
    unittest.main()
