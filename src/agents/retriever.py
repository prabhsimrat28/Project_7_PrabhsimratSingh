from src.models.state import AgentState
from src.models.schema import AgentResponse, QueryAnalysis
from src.rag.retriever import retrieve_context
from src.utils.logging_config import get_logger

logger=get_logger(__name__)

def retriever_node(state: AgentState) -> dict:
    """
    Retrieve relevant context documents based on the refined search query and optional metadata.
    Returns the update dict for AgentState['retrieved_docs'].
    """
    try:
        analysis = state["query_analysis"]
        search_query = analysis.search_query
        if analysis.intent=="general":
            category = None
        else:
            category = analysis.intent

        product_name = analysis.target_name

        retrieved_docs = retrieve_context(
            query=search_query,
            category=category,
            product_name=product_name
        )

        if not retrieved_docs and product_name:
            retrieved_docs = retrieve_context(
                query=search_query,
                category=category,
            )

        if not retrieved_docs and category:
            retrieved_docs = retrieve_context(
                query=search_query
            )

        return {"retrieved_docs": retrieved_docs}
    
    except Exception as e:
        logger.error(f"Retrieval failed: {e}")
        return {"retrieved_docs": [], "error": "Knowledge base temporarily unavailable."}