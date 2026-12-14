"""Custom workflow metrics for evaluating the Incedo Agentic AI pipeline."""

from typing import Any, Dict, List


def compute_custom_metrics(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Compute non-RAGAS operational and agentic metrics across evaluated runs.

    Expected keys per record:
      - latency_sec (float)
      - expected_intent (str)
      - predicted_intent (str | None)
      - judge_is_faithful (bool | None)
      - judge_faithfulness_score (float | None)
      - resolver_confidence (float | None)
      - error (str | None)
    """
    total = len(records)
    if total == 0:
        return {}

    latencies = [r["latency_sec"] for r in records if r.get("latency_sec") is not None]
    intent_evals = [
        r.get("predicted_intent") == r.get("expected_intent")
        for r in records
        if r.get("expected_intent") is not None
    ]
    faithful_flags = [
        bool(r["judge_is_faithful"])
        for r in records
        if r.get("judge_is_faithful") is not None
    ]
    judge_scores = [
        r["judge_faithfulness_score"]
        for r in records
        if r.get("judge_faithfulness_score") is not None
    ]
    resolver_confs = [
        r["resolver_confidence"]
        for r in records
        if r.get("resolver_confidence") is not None
    ]
    errors = [r for r in records if r.get("error")]

    return {
        "total_queries": total,
        "avg_latency_sec": round(sum(latencies) / len(latencies), 2) if latencies else None,
        "intent_accuracy": round(sum(intent_evals) / len(intent_evals), 4) if intent_evals else None,
        "judge_pass_rate": round(sum(faithful_flags) / len(faithful_flags), 4) if faithful_flags else None,
        "avg_judge_faithfulness": round(sum(judge_scores) / len(judge_scores), 4) if judge_scores else None,
        "avg_resolver_confidence": round(sum(resolver_confs) / len(resolver_confs), 4) if resolver_confs else None,
        "error_count": len(errors),
        "error_rate": round(len(errors) / total, 4),
    }
