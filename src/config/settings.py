from pydantic_settings import BaseSettings,SettingsConfigDict
from dotenv import load_dotenv
load_dotenv()
class Settings(BaseSettings):
    model_name: str = "gpt-4"
    embedding_model_name: str = "text-embedding-3-large"
    openai_api_key: str = ""
    tavily_api_key: str = ""
    langsmith_api_key: str = ""
    qdrant_api_key: str = ""
    qdrant_url: str = ""
    qdrant_collection_name: str = "incendo-collection"
    chunk_size: int = 1000
    overlap_size: int = 200
    top_k: int = 5
    max_iterations: int = 5
    confidence_threshold: float = 0.7
    temperature: float = 0.0


    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8",extra="ignore")

settings = Settings()