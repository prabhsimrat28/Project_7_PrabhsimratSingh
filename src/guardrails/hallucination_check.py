from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from src.config.settings import settings
from src.models.schema import AgentResponse,HallucinationCheck
from src.tools import ALL_TOOLS
from src.models.state import AgentState
from src.agents.resolver import format_context_for_prompt
from src.utils.logging_config import get_logger

logger=get_logger(__name__)

SYSTEM_PROMPT = """You are a strict Faithfulness & Hallucination Judge for an enterprise AI assistant.
Your job is to verify whether every factual claim in the Agent Answer is grounded ONLY in the provided evidence.

Approved Evidence Sources:
1. Retrieved Documents (enterprise knowledge chunks)
2. Tool Outputs (calculator results, current date, live web search results)

Evaluation Rules:
1. Every factual claim, number, policy rule, product feature, or date in the Agent Answer MUST be directly supported by either the Retrieved Documents or Tool Outputs.
2. Do NOT use your own pre-trained knowledge to assume a claim is true. If a fact is missing from the evidence, list it under unsupported_claims.
3. Explicitly stating that certain information is missing or unavailable in the documents is FAITHFUL (not a hallucination).
4. Purely structural phrasing, Markdown formatting, or summary transitions are faithful as long as they do not introduce unsupported facts.

Scoring Rubric (faithfulness_score from 0.0 to 1.0):
- 1.0: Every claim is directly and accurately supported by the evidence.
- 0.7 - 0.9: Supported overall, with very minor paraphrasing nuances.
- Below 0.7: Contains fabricated numbers, unsupported policy claims, or facts absent from the evidence (set is_faithful=False).

If not faithful, provide clear, actionable feedback telling the Resolver exactly which claims to remove or correct."""


def hallucination_check_node(state: AgentState) -> dict:
    """Checks if the agent's response contains hallucinations."""
    formatted_context=format_context_for_prompt(state.get("retrieved_docs", []))
    tool_outputs = []
    for message in state.get("messages", []):
        if isinstance(message, ToolMessage):
            tool_outputs.append(f"Tool '{message.name}' returned: {message.content}")
            
            
    tool_evidence = "\n".join(tool_outputs) if tool_outputs else "No tools were used."
    user_prompt = f"Original Query: {state['query']}\n\nRetrieved documents: {formatted_context}\n\nTools used:\n{tool_evidence}\n\nAgent Answer:\n{state['agent_response'].answer}"

    initial_messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=user_prompt),
    ]    

    llm = ChatOpenAI(
        model_name=settings.model_name,
        api_key=settings.openrouter_api_key,
        base_url=settings.base_url,
        temperature=settings.temperature,
        timeout=60,
        max_retries=3).with_structured_output(HallucinationCheck, method="function_calling")

    assistant_entry = {
        "role": "assistant",
        "content": state["agent_response"].answer,
        "citations": [c.model_dump() for c in state["agent_response"].source_citations],
        "tools_used": state["agent_response"].tools_used,
    }

    try:
        result = llm.invoke(initial_messages)
        retries = state.get("retry_count", 0)
        if not result.is_faithful or result.faithfulness_score < settings.confidence_threshold:
            new_retries = retries + 1
            update = {
                "hallucination_check": result,
                "retry_count": new_retries,
                "feedback": f"Hallucination check failed: {result.feedback}. Unsupported claims: {result.unsupported_claims}",
            }
            # If max retries reached, route_after_hallucination sends to HITL, so record in chat_history
            if new_retries >= 2:
                update["feedback"] = None
                update["chat_history"] = [{**assistant_entry, "faithfulness_score": result.faithfulness_score, "low_confidence": True}]
            return update

        return {
            "hallucination_check": result,
            "feedback": None,
            "chat_history": [{**assistant_entry, "faithfulness_score": result.faithfulness_score}],
        }

    except Exception as e:
        logger.error(f"Hallucination check failed: {e}")
        fallback = HallucinationCheck(
            is_faithful=False,
            faithfulness_score=0.0,
            feedback=f"Verification check unavailable ({e}); human review required.",
            unsupported_claims=[],
        )
        return {
            "hallucination_check": fallback,
            "retry_count": 2,
            "error": f"Hallucination check failed: {e}",
            "chat_history": [{**assistant_entry, "faithfulness_score": 0.0, "low_confidence": True}],
        }

def route_after_hallucination(state: AgentState)->str:
    verdict=state.get("hallucination_check")
    retries=state.get("retry_count",0)

    if verdict and verdict.is_faithful and verdict.faithfulness_score>=settings.confidence_threshold:
        return "approved"

    if retries<2:
        return "retry"

    #max retries reached so let human review it
    return "approved"
