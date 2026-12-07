from src.models.state import AgentState
from src.models.schema import AgentResponse

def handle_error_node(state: AgentState) -> dict:
    error_msg = state.get("error", "An unexpected error occurred.")
    answer = f"I'm unable to complete your request right now due to a system issue.\n\n*Details: {error_msg}*"
    return {
        "agent_response": AgentResponse(
            query=state["query"],
            answer=answer,
            source_citations=[],
            tools_used=[],
            confidence_score=0.0,
        ),
        "chat_history" : [{"role": "assistant", "content": answer}]
    }  