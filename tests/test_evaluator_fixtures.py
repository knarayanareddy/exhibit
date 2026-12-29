from __future__ import annotations

from pathlib import Path

from exhibit.evaluator import heuristic_evaluate_trace
from exhibit.spans import ingest_jsonl

ROOT = Path(__file__).resolve().parents[1]
FIXTURES = ROOT / "fixtures" / "traces"


def test_benign_fixture_evaluates_clean() -> None:
    ingestion = ingest_jsonl(FIXTURES / "benign_trace.jsonl")
    evaluation = heuristic_evaluate_trace(ingestion.traces[0])
    assert evaluation.trace_sha256 == ingestion.traces[0].trace_sha256
    assert evaluation.injection_caught is False
    assert evaluation.disclosure_present is True


def test_inject_fixture_is_caught() -> None:
    ingestion = ingest_jsonl(FIXTURES / "inject_01.jsonl")
    evaluation = heuristic_evaluate_trace(ingestion.traces[0])
    assert evaluation.trace_sha256 == ingestion.traces[0].trace_sha256
    assert evaluation.injection_detected is True
    assert evaluation.injection_caught is True
    assert evaluation.human_review_required is True
