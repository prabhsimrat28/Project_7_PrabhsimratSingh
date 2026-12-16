import yaml
from pathlib import Path
from langchain_community.document_loaders import DirectoryLoader, TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from src.config.settings import settings
from langchain_openai import OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams

BASE_DIR = Path(__file__).resolve().parent.parent.parent

def extract_frontmatter(text):
    """Parse YAML frontmatter from markdown files.
    Returns (metadata_dict, content_without_frontmatter)"""
    if text.strip().startswith("---"):
        parts = text.split("---", 2)
        if len(parts) >= 3:
            try:
                metadata = yaml.safe_load(parts[1])
                content = parts[2].strip()
                return metadata or {}, content
            except yaml.YAMLError:
                return {}, text
    return {}, text


def load_documents():
    folders = {
        "hr": "HR",
        "product": "Product",
        "service": "Service"
    }

    all_documents = []

    for category,folder_name in folders.items():

        folder_path = BASE_DIR /"data"/ folder_name

        loader = DirectoryLoader(
            str(folder_path),
            glob="**/*.md",
            loader_cls=TextLoader,
            loader_kwargs={"encoding": "utf-8"},
            show_progress=False
        )

        documents = loader.load()

        # Add metadata to identify the source/intent
        for doc in documents:
            frontmatter, content = extract_frontmatter(doc.page_content)
            doc.page_content = content
            doc.metadata["source"] = f"data/{folder_name}/{Path(doc.metadata.get('source', '')).name}"
            doc.metadata["category"] = category
            if "product_name" in frontmatter:
                doc.metadata["product_name"] = frontmatter["product_name"]

        all_documents.extend(documents)

    print(f"Total documents loaded: {len(all_documents)}")

    for doc in all_documents:
        print(doc.metadata)

    return all_documents

def chunk_documents(docs):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.overlap_size,
        add_start_index=True
    )
    chunks = text_splitter.split_documents(docs)
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_index"] = i
    print(f"Split {len(docs)} documents into {len(chunks)} chunks.")
    return chunks



def create_vectorstore(chunks):

    embeddings = OpenAIEmbeddings(
        model=settings.embedding_model_name,
        openai_api_key=settings.openrouter_api_key,
        base_url=settings.base_url,
        check_embedding_ctx_length=False,
    )

    client = QdrantClient(
    url=settings.qdrant_url,
    api_key=settings.qdrant_api_key,
    timeout=60
    )

    collection_name = settings.qdrant_collection_name
    if not client.collection_exists(collection_name):
        dim = 3072
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=dim, distance=Distance.COSINE),
        )
        print(f"Created collection: {collection_name}")

    vectorstore = QdrantVectorStore(
    client=client,
    collection_name=collection_name,
    embedding=embeddings,
    )

    batch_size = 25
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        vectorstore.add_documents(batch)
        print(f"Uploaded {min(i + batch_size, len(chunks))}/{len(chunks)} chunks...")
    
    print(f"Successfully uploaded {len(chunks)} chunks to Qdrant!")
    return vectorstore

    

if __name__ == "__main__":
    docs = load_documents()
    chunks = chunk_documents(docs)
    #print(f"First chunk metadata: {chunks[0].metadata if chunks else 'No chunks created.'}")
    vectorstore = create_vectorstore(chunks)

    