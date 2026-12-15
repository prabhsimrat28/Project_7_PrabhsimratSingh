from langgraph.graph import START,END,StateGraph
from .orchestrator import route_query,analyze_user_query,handle_out_of_scope
from .resolver import format_response_node,resolver_node
from .retriever import retriever_node
from src.models.state import AgentState
from langgraph.prebuilt import ToolNode, tools_condition
from src.tools import ALL_TOOLS
from src.guardrails.hallucination_check import hallucination_check_node,route_after_hallucination
from src.guardrails.hitl import human_review_node,route_after_hitl
from src.utils.error_handling_node import handle_error_node
import sqlite3
from langgraph.checkpoint.sqlite import SqliteSaver

conn=sqlite3.connect(database="chatbot.db", check_same_thread=False)
checkpointer=SqliteSaver(conn)
def route_after_resolver(state: AgentState) -> str:
    if state.get("error"):
        return "handle_error"
    return tools_condition(state)


graph=StateGraph(AgentState)

graph.add_node('analyse_user_query',analyze_user_query)
graph.add_node('retriever', retriever_node)
graph.add_node('handle_out_of_scope',handle_out_of_scope)
graph.add_node('resolver', resolver_node)
graph.add_node('format_response', format_response_node)
graph.add_node('tools', ToolNode(ALL_TOOLS,handle_tool_errors=True))
graph.add_node('hallucination_check_node',hallucination_check_node)
graph.add_node('handle_error',handle_error_node)
graph.add_node('human_review',human_review_node)

graph.add_edge(START,'analyse_user_query')
graph.add_conditional_edges('analyse_user_query',route_query,{
    'retriever_node': 'retriever',
    'handle_out_of_scope':'handle_out_of_scope',
    'handle_error': 'handle_error' 
})
graph.add_edge('handle_out_of_scope',END)
graph.add_edge('retriever', 'resolver')
graph.add_conditional_edges(
    'resolver',
    route_after_resolver,
    {
        "tools": "tools",
        "__end__": "format_response",
        "handle_error": "handle_error",
    }
)
graph.add_edge('tools', 'resolver')
graph.add_edge('format_response', 'hallucination_check_node')
graph.add_conditional_edges(
    'hallucination_check_node',
    route_after_hallucination,
    {
        'retry':'resolver',
        'approved': 'human_review'
    }
)
graph.add_edge('handle_error', END)
graph.add_conditional_edges(
    'human_review',
    route_after_hitl,
    {
        'revise':'analyse_user_query',
        'approved': END
    }
)
workflow=graph.compile(checkpointer=checkpointer)

def get_all_threads():
    all_threads = set()
    for ckpt in checkpointer.list(None):
        all_threads.add(ckpt.config["configurable"]["thread_id"])
    return list(all_threads)


def delete_thread(thread_id: str) -> None:
    """Permanently delete all SQLite checkpoints for a conversation thread."""
    checkpointer.delete_thread(thread_id)