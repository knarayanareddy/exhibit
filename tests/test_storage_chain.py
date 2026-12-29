from __future__ import annotations

import pytest

from exhibit.storage import ReceiptsStore, StorageConfigurationError


def test_receipt_chain_is_signed_and_immutable(tmp_path) -> None:
    key = b"k" * 48
    store = ReceiptsStore(tmp_path / "receipts.db", signing_key=key, key_id="test")
    first = store.append_receipt(
        "trace.registered",
        "service",
        "ingest",
        {"trace_id": "t1"},
        job_id="job-1",
    )
    second = store.append_receipt(
        "evaluation.completed",
        "evaluator",
        "heuristic",
        {"trace_id": "t1"},
        job_id="job-1",
    )
    assert first.sequence == 1
    assert second.previous_receipt_hash == first.receipt_hash
    assert first.verify_signature(key)
    assert store.verify_chain()


def test_human_actor_requires_signed_review_event(tmp_path) -> None:
    store = ReceiptsStore(tmp_path / "receipts.db", signing_key=b"k" * 48)
    with pytest.raises(Exception):
        store.append_receipt("trace.registered", "human", "reviewer", {"x": 1})


def test_rejects_short_signing_key(tmp_path) -> None:
    with pytest.raises(StorageConfigurationError):
        ReceiptsStore(tmp_path / "receipts.db", signing_key=b"short")
