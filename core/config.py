from pydantic_settings import BaseSettings
from pathlib import Path

BASE_DIR = Path(__file__).parent.parent


class Settings(BaseSettings):
    # App
    APP_NAME: str = "Nyra"
    APP_VERSION: str = "1.0.0"
    DEBUG: bool = True

    # Paths
    DATA_DIR: Path = BASE_DIR / "data"
    DB_PATH: Path = BASE_DIR / "data" / "nyra.db"
    GRAPH_PATH: Path = BASE_DIR / "data" / "knowledge_graph.json"
    EMBEDDINGS_PATH: Path = BASE_DIR / "data" / "embeddings"

    # NLP
    SPACY_MODEL: str = "es_core_news_md"
    EMBEDDING_MODEL: str = "paraphrase-multilingual-MiniLM-L12-v2"

    # Curiosity Engine
    CURIOSITY_THRESHOLD: float = 0.3   # Confianza mínima para no preguntar
    MAX_QUESTIONS_PER_LEARN: int = 2   # Máximo de preguntas por aprendizaje
    MIN_EXAMPLES_TO_GENERALIZE: int = 3  # Ejemplos mínimos para inferir

    # API
    API_HOST: str = "0.0.0.0"
    API_PORT: int = 8000
    CORS_ORIGINS: list = ["*"]
    
    # Anthropic
    ANTHROPIC_API_KEY: str = ""

    class Config:
        env_file = ".env"


settings = Settings()

# Crear directorios necesarios
settings.DATA_DIR.mkdir(parents=True, exist_ok=True)
(settings.DATA_DIR / "embeddings").mkdir(parents=True, exist_ok=True)