from pydantic_settings import BaseSettings,SettingsConfigDict
from dotenv import load_dotenv
load_dotenv()
class Settings(BaseSettings):
    model_name: str = "openai/gpt-6-luna"
    embedding_model_name: str = "openai/text-embedding-3-large"
    openrouter_api_key: str = ""
    tavily_api_key: str = ""
    langsmith_api_key: str = ""
    qdrant_api_key: str = ""
    qdrant_url: str = ""
    qdrant_collection_name: str = "incendo-collection"
    chunk_size: int = 1000
    overlap_size: int = 200
    top_k: int = 7
    max_iterations: int = 5
    confidence_threshold: float = 0.65
    temperature: float = 0.0
    base_url: str = "https://openrouter.ai/api/v1"


    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8",extra="ignore")

settings = Settings()