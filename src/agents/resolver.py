from typing import List, Optional
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_openai import ChatOpenAI
from langchain_core.documents import Document
from src.config.settings import settings
from src.models.schema import AgentResponse, SourceCitation, QueryAnalysis
from src.tools import ALL_TOOLS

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


class ResolverAgent:
    def __init__(self):
        self.llm = ChatOpenAI(
            model_name=settings.model_name,
            openai_api_key=settings.openai_api_key,
            temperature=0.0
        )
        self.tools_llm=self.llm.bind_tools(ALL_TOOLS)
        self.structured_llm=self.llm.with_structured_output(AgentResponse)

    def resolve(self,query: str, retrieved_docs: List[Document] ) -> AgentResponse:
        
        formatted_context = format_context_for_prompt(retrieved_docs)

        # Create system and human messages for the LLM
        system_message = SystemMessage(content=RESOLVER_SYSTEM_PROMPT)
        human_message = HumanMessage(content=f"""
        User Query: {query}
        Retrieved Context: {formatted_context}
        Please generate the structured response according to the schema""")

        llm_response = self.structured_llm.invoke([system_message, human_message])

        return llm_response