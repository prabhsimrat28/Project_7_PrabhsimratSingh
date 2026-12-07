from typing import TypedDict, Annotated, List, Optional
from pydantic import BaseModel, Field
from langchain_core.messages import BaseMessage
from langchain_core.documents import Document
from langgraph.graph.message import add_messages
from src.models.schema import AgentResponse, SourceCitation, QueryAnalysis, HallucinationCheck
from operator import add
class AgentState(TypedDict):
    query: str
    retrieved_docs: List[Document]
    messages: Annotated[List[BaseMessage], add_messages]    
    query_analysis: Optional[QueryAnalysis]
    agent_response: Optional[AgentResponse]
    hallucination_check:Optional[HallucinationCheck]
    retry_count: int
    human_approved: bool
    feedback: Optional[str]
    error : Optional[str]
    chat_history: Annotated[List[dict],add]

