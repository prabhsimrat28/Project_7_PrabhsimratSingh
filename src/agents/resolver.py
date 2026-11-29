from typing import List
from langchain_core.messages import SystemMessage, HumanMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from src.config.settings import settings
from src.models.schema import AgentResponse
from src.tools import ALL_TOOLS
from src.models.state import AgentState


RESOLVER_SYSTEM_PROMPT = """You are the Incedo Enterprise Resolver Agent.
Your role is to solve the user's business query accurately using ONLY the provided enterprise context and external tools when necessary.
Guidelines:
1. Grounding: Answer strictly using facts from the provided context. If the context does not contain enough information, state clearly what is missing and adjust confidence accordingly.
2. Citations: Every key claim should cite its source document, category, chunk_index, and an exact snippet.
3. Tools: If mathematical computations, date calculations, or external live web info is required, invoke the appropriate tools.
4. Confidence: Provide an honest confidence score between 0.0 and 1.0:
   - 0.9 - 1.0: Factually complete, directly supported by context.
   - 0.7 - 0.8: Partially supported or inferred with high probability.
   - Below 0.7: Speculative, missing documents, or contradictory evidence.
5. Format: Return the final answer in clean, readable Markdown.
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
             api_key=settings.openai_api_key,
             temperature=settings.temperature)
        return llm.bind_tools(ALL_TOOLS)

def get_structured_llm():
     """LLM with structured output — used in the format_response node."""
     llm = ChatOpenAI(
         model_name=settings.model_name,
         api_key=settings.openai_api_key,
         temperature=settings.temperature)
     return llm.with_structured_output(AgentResponse)


def resolver_node(state: AgentState) -> dict:
    """Reasons over retrieved context and decides whether to call a tool or not."""
    llm=get_tools_llm()
    messages=state.get("messages",[])

    #means that last call was a toolcall
    if messages and isinstance(messages[-1],ToolMessage):
        response=llm.invoke(messages)
        return {"messages": [response]}

    else:
         formatted_context=format_context_for_prompt(state.get("retrieved_docs",[]))
         user_prompt = f"User Query: {state['query']}\n\nRetrieved Context:\n{formatted_context}"
    if state.get("feedback"):
        user_prompt += f"\n\nHuman Feedback to address: {state['feedback']}"
    initial_messages = [
        SystemMessage(content=RESOLVER_SYSTEM_PROMPT),
        HumanMessage(content=user_prompt),
    ]
    response = llm.invoke(initial_messages)
    # Return all three so add_messages saves the prompt + tool call for the loop & formatter
    return {"messages": initial_messages + [response]}




#To return final response in the form of AgentResponse
def format_response_node(state: AgentState) -> dict:
    """
    Format the final response from the Resolver Agent into a structured AgentResponse.
    Returns the update dict for AgentState['agent_response'].
    """
    llm = get_structured_llm()
    messages=state["messages"]+[
        HumanMessage("Format the following context and tools usage into a structured AgentResponse with citations, tools used, confidence score, and final answer in Markdown:")
    ]
    response: AgentResponse = llm.invoke(messages)
    return {"agent_response": response}