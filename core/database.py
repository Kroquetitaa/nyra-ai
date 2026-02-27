from sqlalchemy import create_engine, Column, String, Float, DateTime, Text, Integer, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
from core.config import settings

engine = create_engine(f"sqlite:///{settings.DB_PATH}", echo=False)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()


class KnowledgeEntry(Base):
    """Cada cosa que Nyra aprende"""
    __tablename__ = "knowledge_entries"

    id = Column(String, primary_key=True)
    subject = Column(String, index=True)        
    relation = Column(String)                    
    obj = Column(String, index=True)            
    confidence = Column(Float, default=1.0)     
    source = Column(String, default="user")     
    raw_text = Column(Text)                  
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)
    times_reinforced = Column(Integer, default=1)  


class Episode(Base):
    """Memoria episódica: qué aprendió Nyra y cuándo"""
    __tablename__ = "episodes"

    id = Column(String, primary_key=True)
    session_id = Column(String, index=True)
    input_text = Column(Text)
    learned_facts = Column(Text)  
    questions_asked = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)


class ConceptNode(Base):
    """Conceptos que Nyra conoce"""
    __tablename__ = "concept_nodes"

    id = Column(String, primary_key=True)
    name = Column(String, unique=True, index=True)
    category = Column(String, default="unknown") 
    confidence = Column(Float, default=0.5)
    example_count = Column(Integer, default=0)
    embedding_id = Column(String)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow)


class CuriosityLog(Base):
    """Registro de preguntas que Nyra ha hecho"""
    __tablename__ = "curiosity_log"

    id = Column(String, primary_key=True)
    question = Column(Text)
    about_concept = Column(String)
    reason = Column(String) 
    answered = Column(Boolean, default=False)
    answer = Column(Text)
    created_at = Column(DateTime, default=datetime.utcnow)


def init_db():
    Base.metadata.create_all(bind=engine)
    print("✅ Base de datos Nyra inicializada")


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
