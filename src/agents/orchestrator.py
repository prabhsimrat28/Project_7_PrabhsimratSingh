from typing import List, Optional
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from src.config.settings import settings
from src.models.schema import AgentResponse, SourceCitation, QueryAnalysis
from src.tools import ALL_TOOLS
from src.models.state import AgentState
SYSTEM_PROMPT = """You are the Lead Orchestrator for Incedo Enterprise Assistant.
Your job is to analyze the incoming business request. Each request will have exactly ONE primary intent.

Guidelines:
1. Intent Classification: Classify into exactly one category: 'hr', 'product', 'service', 'general', or 'out_of_scope'.
2. Entity Identification: If the query mentions a specific product (e.g., IncedoPay, Incedo DataXel, Incedo Navigator, Incedo Lighthouse, Incedo brAInspark) or service (e.g., AI&Data, CyberSecurity), extract its exact name as target_name.
3. Query Refinement: Create a refined search_query optimized for semantic search in the enterprise knowledge base.
4. Scope Check: If the question is completely unrelated to Incedo's enterprise domain, classify it as 'out_of_scope'.
5. Feedback Handling: If previous human feedback is present, incorporate it to refine your interpretation.
"""
def analyze_user_query(state: AgentState) -> dict:
    """
    Analyze the user's query to determine intent, decomposition, and relevant entities.
    Returns the update dict for AgentState['query_analysis'].
    """
    llm = ChatOpenAI(
        model_name=settings.model_name,
        api_key=settings.openai_api_key,
        temperature=0.0
    )
    
    # Prepare the prompt for the LLM
    user_content = f"User Query: {state['query']}"
    if state.get("feedback"):
        user_content += f"\n\nPrevious Human Feedback (refine your analysis based on this): {state['feedback']}"
    messages = [
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=f"{user_content}\n\nPlease provide a structured analysis.")
    ]
    structured_llm=llm.with_structured_output(QueryAnalysis)
    response: QueryAnalysis= structured_llm.invoke(messages)
    return {"query_analysis": response}


def handle_out_of_scope(state: AgentState) -> dict:
    """
    Handle out-of-scope queries by generating a polite response.
    Returns the update dict for AgentState['agent_response'].
    """
    analysis= state["query_analysis"]
    response = AgentResponse(
        query=state["query"],
        answer=(
            "I apologize, but your request appears to be outside my scope of assistance. "
            "I am designed to assist specifically with **Incedo's HR policies, products, and enterprise services**. "
            f"\n\n*Reasoning: {analysis.reasoning}*"
        ),
        source_citations=[],
        tools_used=[],
        confidence_score=1.0,  # 100% confident that it is out of scope
    )
    return {"agent_response": response}

def route_query(state: AgentState) -> str:
    """
    Route the query based on its intent.
    Returns the update dict for AgentState['agent_response'].
    """
    intent = state["query_analysis"].intent
    if not intent or intent == "out_of_scope":
        return "handle_out_of_scope"
    else:
        return "retriever_node"
