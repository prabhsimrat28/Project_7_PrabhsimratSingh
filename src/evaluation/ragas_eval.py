"""End-to-end RAGAS + custom agentic evaluation runner."""

import argparse
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional
import uuid

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from src.agents.graph import workflow
from src.config.settings import settings
from src.evaluation.metrics import compute_custom_metrics
from src.utils.logging_config import get_logger

logger = get_logger(__name__)

EVAL_DIR = Path(__file__).resolve().parent
GOLDEN_DATASET_PATH = EVAL_DIR / "golden_dataset.json"
RESULTS_CSV_PATH = EVAL_DIR / "eval_results.csv"
SUMMARY_JSON_PATH = EVAL_DIR / "eval_summary.json"


def load_golden_dataset(
    path: Path = GOLDEN_DATASET_PATH,
    limit: Optional[int] = None,
) -> List[Dict[str, Any]]:
    """Load golden Q&A items from JSON."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data[:limit] if limit else data


def run_workflow_on_dataset(dataset: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Execute the LangGraph workflow on each golden question and capture:
      - RAGAS sample fields (user_input, retrieved_contexts, response, reference)
      - Custom operational metrics (latency, intent accuracy, judge score)
    """
    records: List[Dict[str, Any]] = []

    for idx, item in enumerate(dataset, start=1):
        question = item["question"]
        ground_truth = item["ground_truth"]
        expected_intent = item.get("expected_intent")

        print(f"[{idx}/{len(dataset)}] Running: {question[:75]}...")
        thread_id = f"eval-{uuid.uuid4()}"
        config = {"configurable": {"thread_id": thread_id}}

        start = time.perf_counter()
        error_msg = None
        try:
            # Graph pauses cleanly at human_review_node interrupt; state already holds everything needed
            workflow.invoke({"query": question}, config=config)
        except Exception as e:
            logger.error(f"Evaluation run failed on item {idx}: {e}")
            error_msg = str(e)
        latency = round(time.perf_counter() - start, 2)

        snapshot = workflow.get_state(config)
        values = snapshot.values if snapshot and snapshot.values else {}

        retrieved_docs = values.get("retrieved_docs") or []
        retrieved_contexts = [doc.page_content for doc in retrieved_docs]

        agent_response = values.get("agent_response")
        answer = agent_response.answer if agent_response else ""
        resolver_conf = agent_response.confidence_score if agent_response else None
        tools_used = agent_response.tools_used if agent_response else []

        query_analysis = values.get("query_analysis")
        predicted_intent = query_analysis.intent if query_analysis else None

        hallucination_check = values.get("hallucination_check")
        judge_faithful = hallucination_check.is_faithful if hallucination_check else None
        judge_score = hallucination_check.faithfulness_score if hallucination_check else None

        records.append({
            "user_input": question,
            "retrieved_contexts": retrieved_contexts,
            "response": answer,
            "reference": ground_truth,
            "expected_intent": expected_intent,
            "predicted_intent": predicted_intent,
            "intent_match": (predicted_intent == expected_intent) if expected_intent else None,
            "latency_sec": latency,
            "resolver_confidence": resolver_conf,
            "judge_is_faithful": judge_faithful,
            "judge_faithfulness_score": judge_score,
            "tools_used": ", ".join(tools_used),
            "error": error_msg or values.get("error"),
        })

    return records


def run_ragas_evaluation(records: List[Dict[str, Any]]):
    """Evaluate collected workflow runs using RAGAS with OpenRouter LLM & Embeddings."""
    from ragas import EvaluationDataset, RunConfig, evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        Faithfulness,
        LLMContextPrecisionWithReference,
        LLMContextRecall,
        ResponseRelevancy,
    )

    ragas_samples = [
        {
            "user_input": r["user_input"],
            "retrieved_contexts": r["retrieved_contexts"] or [""],
            "response": r["response"] or "",
            "reference": r["reference"],
        }
        for r in records
    ]
    eval_dataset = EvaluationDataset.from_list(ragas_samples)

    evaluator_llm = LangchainLLMWrapper(
        ChatOpenAI(
            model=settings.model_name,
            api_key=settings.openrouter_api_key,
            base_url=settings.base_url,
            temperature=0.0,
            timeout=90,
            max_retries=3,
        )
    )
    evaluator_embeddings = LangchainEmbeddingsWrapper(
        OpenAIEmbeddings(
            model=settings.embedding_model_name,
            api_key=settings.openrouter_api_key,
            base_url=settings.base_url,
            check_embedding_ctx_length=False,
        )
    )

    metrics = [
        Faithfulness(),
        ResponseRelevancy(),
        LLMContextPrecisionWithReference(),
        LLMContextRecall(),
    ]

    run_config = RunConfig(max_workers=4, timeout=120)
    result = evaluate(
        dataset=eval_dataset,
        metrics=metrics,
        llm=evaluator_llm,
        embeddings=evaluator_embeddings,
        run_config=run_config,
    )
    return result


def main(limit: Optional[int] = None) -> None:
    dataset = load_golden_dataset(limit=limit)
    print(f"Loaded {len(dataset)} test cases from {GOLDEN_DATASET_PATH.name}.")

    records = run_workflow_on_dataset(dataset)
    custom_summary = compute_custom_metrics(records)

    print("\nRunning RAGAS evaluation...")
    ragas_result = run_ragas_evaluation(records)
    ragas_df = ragas_result.to_pandas()

    # Compute mean RAGAS scores before merging custom numeric columns
    ragas_summary = {
        col: round(float(ragas_df[col].mean()), 4)
        for col in ragas_df.select_dtypes(include="number").columns
    }

    # Merge custom operational columns onto RAGAS per-row results
    for col in [
        "expected_intent",
        "predicted_intent",
        "intent_match",
        "latency_sec",
        "resolver_confidence",
        "judge_is_faithful",
        "judge_faithfulness_score",
        "tools_used",
        "error",
    ]:
        ragas_df[col] = [r[col] for r in records]

    ragas_df.to_csv(RESULTS_CSV_PATH, index=False, encoding="utf-8")

    full_summary = {
        "ragas_metrics": ragas_summary,
        "custom_metrics": custom_summary,
    }
    with open(SUMMARY_JSON_PATH, "w", encoding="utf-8") as f:
        json.dump(full_summary, f, indent=2)

    print("\n=== EVALUATION SUMMARY ===")
    print(json.dumps(full_summary, indent=2))
    print(f"\nSaved per-query results to: {RESULTS_CSV_PATH}")
    print(f"Saved summary report to:   {SUMMARY_JSON_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run RAGAS & custom evaluation on Incedo workflow.")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N questions.")
    args = parser.parse_args()
    main(limit=args.limit)
