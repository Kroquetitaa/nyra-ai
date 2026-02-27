import json
import uuid
from typing import List, Dict, Optional
from datetime import datetime
from sqlalchemy.orm import Session
from core.database import Episode, KnowledgeEntry


class MemorySystem:
    """
    Sistema de memoria de Nyra.
    - Memoria episódica: recuerda cuándo y cómo aprendió algo
    - Memoria semántica: lo que sabe sobre el mundo
    """

    def __init__(self):
        self.current_session_id = str(uuid.uuid4())
        print(f"🧠 Sesión de memoria iniciada: {self.current_session_id[:8]}...")

    def record_episode(
        self,
        input_text: str,
        learned_facts: List[Dict],
        questions_asked: List[Dict],
        db: Session
    ) -> str:
        """Registra un episodio de aprendizaje"""
        episode = Episode(
            id=str(uuid.uuid4()),
            session_id=self.current_session_id,
            input_text=input_text,
            learned_facts=json.dumps(learned_facts, ensure_ascii=False),
            questions_asked=json.dumps(questions_asked, ensure_ascii=False)
        )
        db.add(episode)
        db.commit()
        return episode.id

    def get_history(self, db: Session, limit: int = 10) -> List[Dict]:
        """Retorna el historial de aprendizaje"""
        episodes = db.query(Episode).order_by(Episode.created_at.desc()).limit(limit).all()
        return [
            {
                "id": ep.id,
                "input": ep.input_text,
                "facts_count": len(json.loads(ep.learned_facts or "[]")),
                "questions_count": len(json.loads(ep.questions_asked or "[]")),
                "session": ep.session_id[:8],
                "timestamp": str(ep.created_at)
            }
            for ep in episodes
        ]

    def search_memory(self, query: str, db: Session) -> List[Dict]:
        """Busca en la memoria por término"""
        # Buscar en KnowledgeEntries
        results = db.query(KnowledgeEntry).filter(
            (KnowledgeEntry.subject.contains(query)) |
            (KnowledgeEntry.obj.contains(query)) |
            (KnowledgeEntry.raw_text.contains(query))
        ).order_by(KnowledgeEntry.confidence.desc()).limit(10).all()

        return [
            {
                "subject": r.subject,
                "relation": r.relation,
                "object": r.obj,
                "confidence": r.confidence,
                "times_reinforced": r.times_reinforced,
                "learned_at": str(r.created_at),
                "source": r.source
            }
            for r in results
        ]

    def get_all_knowledge(self, db: Session) -> List[Dict]:
        """Retorna todo lo que Nyra sabe"""
        entries = db.query(KnowledgeEntry).order_by(
            KnowledgeEntry.confidence.desc()
        ).all()

        return [
            {
                "subject": e.subject,
                "relation": e.relation,
                "object": e.obj,
                "confidence": e.confidence,
                "times_reinforced": e.times_reinforced,
                "source": e.source,
                "learned_at": str(e.created_at)
            }
            for e in entries
        ]

    def get_stats(self, db: Session) -> Dict:
        """Estadísticas de memoria"""
        total_facts = db.query(KnowledgeEntry).count()
        total_episodes = db.query(Episode).count()
        avg_confidence = db.query(KnowledgeEntry).all()

        avg_conf = 0
        if avg_confidence:
            avg_conf = sum(e.confidence for e in avg_confidence) / len(avg_confidence)

        return {
            "total_facts": total_facts,
            "total_episodes": total_episodes,
            "average_confidence": round(avg_conf, 3),
            "current_session": self.current_session_id[:8]
        }
