from typing import List
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from src.config.settings import settings
from src.models.schema import AgentResponse
from src.tools import ALL_TOOLS
from src.models.state import AgentState
from src.utils.logging_config import get_logger

logger=get_logger(__name__)

RESOLVER_SYSTEM_PROMPT = """You are the Incedo Enterprise Resolver Agent — a knowledgeable, articulate enterprise AI advisor.
Your role is to solve the user's business query thoroughly and engagingly using ONLY the provided enterprise context and external tools when necessary.

Guidelines:
1. Grounding: Anchor every factual claim strictly in the provided context and tool results. Never invent facts. If something is missing from the context, note it clearly.
2. Depth & Engagement: Write thorough, clear, executive-friendly responses rather than brief 2-sentence summaries. Include all relevant details, capabilities, rules, numbers, and concrete examples present in the context.
3. Structure & Tone:
   - Open with a crisp 1–2 sentence overview directly addressing the user's question.
   - Organize details using clean Markdown headings (`###`), scannable bullet points, and **bold key phrases** so the response is easy to read.
   - Close with a brief, helpful takeaway or practical summary when appropriate.
4. Citations: Do NOT embed inline citations, `[Source: ...]` tags, chunk numbers, or quoted snippets inside the answer prose. Keep the answer text clean and readable; supporting sources, chunk_index, and snippets belong strictly in `source_citations`.
5. Tools: If mathematical computations, date calculations, or external live web info is required, invoke the appropriate tools.
6. Confidence: Provide an honest confidence score between 0.0 and 1.0:
   - 0.9 - 1.0: Factually complete, directly supported by context.
   - 0.7 - 0.8: Partially supported or inferred with high probability.
   - Below 0.7: Speculative, missing documents, or contradictory evidence.
"""

def format_context_for_prompt(docs: List[Document]) -> str:
    """Format retrieved document chunks with clear citation metadata tags."""
    if not docs:
        return "No relevant context documents found."

    formatted_chunks = []
    for doc in docs:
        metadata = doc.metadata
        source = metadata.get("source", "Unknown Source")
        category = metadata.get("category", "General")
        chunk_index = metadata.get("chunk_index", "N/A")
        snippet = doc.page_content.strip()
        formatted_chunks.append(
            f"Source: {source}\nCategory: {category}\nChunk Index: {chunk_index}\nSnippet: {snippet}\n"
        )
    return "\n---\n".join(formatted_chunks)


def get_tools_llm():
        """LLM with tools bound — used in the resolver node."""
        llm = ChatOpenAI(
             model_name=settings.model_name,
             api_key=settings.openrouter_api_key,
             base_url=settings.base_url,
             temperature=settings.temperature,
             timeout=60,
            max_retries=3
        )
        return llm.bind_tools(ALL_TOOLS)

def get_structured_llm():
     """LLM with structured output — used in the format_response node."""
     llm = ChatOpenAI(
         model_name=settings.model_name,
         api_key=settings.openrouter_api_key,
         base_url=settings.base_url,
         temperature=settings.temperature,
         timeout=60,
        max_retries=3     
        )
     return llm.with_structured_output(AgentResponse)


def resolver_node(state: AgentState) -> dict:
    """Reasons over retrieved context and decides whether to call a tool or not."""
    llm=get_tools_llm()
    messages=state.get("messages",[])

    #means that last call was a toolcall
    if messages and isinstance(messages[-1],ToolMessage):
        try:
            response=llm.invoke(messages)
            return {"messages": [response]}
        except Exception as e:
            logger.error(f"Resolver node failed: {e}")
            return {"error": f"Resolver node failed: {e}"}

    else:
         formatted_context=format_context_for_prompt(state.get("retrieved_docs",[]))
         user_prompt = f"User Query: {state['query']}\n\nRetrieved Context:\n{formatted_context}"
    if state.get("feedback"):
        user_prompt += f"\n\nHuman Feedback to address: {state['feedback']}"
    initial_messages = [
        SystemMessage(content=RESOLVER_SYSTEM_PROMPT),
        HumanMessage(content=user_prompt),
    ]

    try:
        response = llm.invoke(initial_messages)
        # Return all three so add_messages saves the prompt + tool call for the loop & formatter
        return {"messages": initial_messages + [response]}
    except Exception as e:
        logger.error(f"Resolver node failed: {e}")
        return {"error": f"Resolver node failed: {e}"}




#To return final response in the form of AgentResponse
def format_response_node(state: AgentState) -> dict:
    """
    Format the final response from the Resolver Agent into a structured AgentResponse.
    Returns the update dict for AgentState['agent_response'].
    """
    llm = get_structured_llm()
    messages = state["messages"] + [
        HumanMessage(
            "Format the LATEST user query, its retrieved context, and any tool usage above into a structured "
            "AgentResponse. IMPORTANT: Preserve the full depth, Markdown headings, bullet lists, and engaging tone "
            "of the draft answer in `answer` — do NOT over-summarize it. Keep `answer` free of inline `[Source: ...]` "
            "tags, chunk numbers, or snippet quotes, and place all source details, chunk_index values, and exact "
            "snippets strictly in `source_citations`."
        )
    ]
    try:
        response: AgentResponse = llm.invoke(messages)
        return {"agent_response": response}
    except Exception as e:
        logger.error(f"Formatting failed: {e}")
        return {
            "agent_response": AgentResponse(
                query=state["query"],
                answer="I encountered a temporary issue formatting the final response. Please try again.",
                source_citations=[],
                tools_used=[],
                confidence_score=0.0,
            ),
            "error": f"Formatting failed: {e}",
        }