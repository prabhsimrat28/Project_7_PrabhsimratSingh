from langgraph.types import interrupt, Command
from src.models.state import AgentState

def human_review_node(state: AgentState) -> dict:
    """
    This node is triggered when the agent needs human intervention.
    """
    decision=interrupt({
        "query": state["query"],
        "answer": state["agent_response"].answer,
        "faithfulness_score": (
            state["hallucination_check"].faithfulness_score
            if state.get("hallucination_check") else None
        ),
    })

    approved= decision.get("approved", False)
    feedback= decision.get("feedback")

    if approved:
        return {"human_approved": True, "feedback": None}

    else:
        # If not approved, we can log the feedback for further analysis or retraining
        return {"human_approved": False, "feedback": feedback, "retry_count": 0,"chat_history": [{"role": "feedback", "content": feedback}]}


def route_after_hitl(state: AgentState) -> str:
    if state.get("human_approved"):
        return "approved"
    else:
        return "revise"