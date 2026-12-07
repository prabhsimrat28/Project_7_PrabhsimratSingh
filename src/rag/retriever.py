from typing import List, Optional
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import  QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http import models
from src.config.settings import settings

def get_vector_store() -> QdrantVectorStore:
    """Get a QdrantVectorStore instance for the specified collection."""
    embeddings = OpenAIEmbeddings(
        model=settings.embedding_model_name,
        openai_api_key=settings.openrouter_api_key,
        base_url=settings.base_url,
        check_embedding_ctx_length=False
    )
    client=QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
        timeout=60
    )

    return QdrantVectorStore(
        client=client,
        collection_name=settings.qdrant_collection_name,
        embedding=embeddings,
    )


def retrieve_context(query:str, category: Optional[str]=None, product_name: Optional[str]=None) -> List[Document]:
    
    """Retrieve relevant context documents from the vector store based on the query with optional metadata filtering."""
    vectorstore = get_vector_store()
    conditions = []
    if category:
        conditions.append(models.FieldCondition(
            key="metadata.category",
            match=models.MatchValue(value=category.lower())
        ))

    if product_name:
        conditions.append(models.FieldCondition(
            key="metadata.product_name",
            match=models.MatchValue(value=product_name)
        ))

    if conditions:
        qdrant_filter = models.Filter(must=conditions)
    else:
        qdrant_filter = None

    results = vectorstore.similarity_search(
        query=query,
        filter=qdrant_filter,
        k=settings.top_k
    )

    return results