"""
Nyra — Motor de Desarrollo Cognitivo
Gestiona el progreso de Nyra a través de las etapas de aprendizaje.
"""

import json
import time
from typing import Dict, List, Optional, Tuple
from sqlalchemy.orm import Session
from core.cognitive_stages import COGNITIVE_STAGES, Stage, CognitiveStage, get_stage
from core.database import KnowledgeEntry, ConceptNode
from nlp.engine import NLPEngine
from graph.knowledge_graph import KnowledgeGraph


class CognitiveDevelopmentEngine:
    """
    Gestiona el aprendizaje de Nyra por etapas cognitivas.
    Como un niño que va de vocales a conceptos complejos.
    """

    STATE_FILE = "data/cognitive_state.json"

    def __init__(self, nlp_engine: NLPEngine, knowledge_graph: KnowledgeGraph):
        self.nlp = nlp_engine
        self.graph = knowledge_graph
        self.current_stage = Stage.BEBE
        self._load_state()

    def _load_state(self):
        """Carga el estado cognitivo guardado"""
        try:
            with open(self.STATE_FILE, "r") as f:
                data = json.load(f)
                self.current_stage = Stage(data.get("stage", 0))
                print(f"🧠 Estado cognitivo cargado: Etapa {self.current_stage.name}")
        except FileNotFoundError:
            self.current_stage = Stage.BEBE
            print("🍼 Nyra empieza desde cero — Etapa: Bebé")

    def _save_state(self):
        """Guarda el estado cognitivo"""
        import os
        os.makedirs("data", exist_ok=True)
        with open(self.STATE_FILE, "w") as f:
            json.dump({"stage": self.current_stage.value}, f)

    def get_current_stage_info(self) -> Dict:
        """Info de la etapa actual"""
        stage = get_stage(self.current_stage)
        return {
            "stage": self.current_stage.value,
            "name": stage.name,
            "age_equiv": stage.age_equiv,
            "description": stage.description,
            "min_facts_to_advance": stage.min_facts_to_advance,
            "total_knowledge_in_stage": len(stage.knowledge),
            "is_final": self.current_stage == Stage.AVANZADO
        }

    def get_progress(self, db: Session) -> Dict:
        """Progreso dentro de la etapa actual"""
        stage = get_stage(self.current_stage)
        total_facts = db.query(KnowledgeEntry).count()
        stage_target = stage.min_facts_to_advance
        progress_pct = min(100, int((total_facts / stage_target) * 100))

        can_advance = total_facts >= stage_target and self.current_stage != Stage.AVANZADO

        return {
            "current_stage": self.current_stage.value,
            "stage_name": stage.name,
            "total_facts": total_facts,
            "stage_target": stage_target,
            "progress_percent": progress_pct,
            "can_advance": can_advance,
            "next_stage": COGNITIVE_STAGES[self.current_stage.value + 1].name
                if self.current_stage != Stage.AVANZADO else None
        }

    def teach_current_stage(self, db: Session, batch_size: int = 10) -> Dict:
        """
        Enseña a Nyra el conocimiento de la etapa actual en lotes.
        Llama a esto repetidamente para un aprendizaje gradual.
        """
        stage = get_stage(self.current_stage)
        already_learned = set(
            f"{e.subject}_{e.relation}_{e.obj}"
            for e in db.query(KnowledgeEntry).all()
        )

        # Filtrar lo que aún no sabe
        pending = [
            phrase for phrase in stage.knowledge
            if not self._is_learned(phrase, already_learned)
        ]

        if not pending:
            return {
                "status": "stage_complete",
                "message": f"¡Nyra ya sabe todo de la etapa '{stage.name}'!",
                "can_advance": True
            }

        # Enseñar en lotes
        batch = pending[:batch_size]
        learned_facts = []

        for phrase in batch:
            parsed = self.nlp.parse(phrase)
            for fact in parsed.facts:
                entry_id = self.graph.add_fact(fact, db)
                learned_facts.append({
                    "subject": fact.subject,
                    "relation": fact.relation,
                    "object": fact.obj
                })

        total_facts = db.query(KnowledgeEntry).count()
        progress = min(100, int((total_facts / stage.min_facts_to_advance) * 100))

        return {
            "status": "learning",
            "stage": stage.name,
            "batch_learned": len(learned_facts),
            "facts": learned_facts,
            "pending": len(pending) - len(batch),
            "total_facts": total_facts,
            "progress_percent": progress,
            "can_advance": total_facts >= stage.min_facts_to_advance
        }

    def teach_full_stage(self, db: Session) -> Dict:
        """Enseña TODA la etapa actual de golpe"""
        stage = get_stage(self.current_stage)
        learned_facts = []
        errors = []

        for phrase in stage.knowledge:
            try:
                parsed = self.nlp.parse(phrase)
                for fact in parsed.facts:
                    self.graph.add_fact(fact, db)
                    learned_facts.append(f"{fact.subject} {fact.relation} {fact.obj}")
            except Exception as e:
                errors.append(str(e))

        total_facts = db.query(KnowledgeEntry).count()

        return {
            "status": "stage_complete",
            "stage": stage.name,
            "phrases_processed": len(stage.knowledge),
            "facts_learned": len(learned_facts),
            "total_facts": total_facts,
            "errors": len(errors),
            "can_advance": total_facts >= stage.min_facts_to_advance
        }

    def advance_stage(self, db: Session) -> Dict:
        """Avanza a la siguiente etapa cognitiva"""
        progress = self.get_progress(db)

        if not progress["can_advance"]:
            return {
                "status": "not_ready",
                "message": f"Nyra necesita {progress['stage_target'] - progress['total_facts']} hechos más para avanzar",
                "progress": progress
            }

        if self.current_stage == Stage.AVANZADO:
            return {
                "status": "max_stage",
                "message": "¡Nyra ya está en la etapa más avanzada!"
            }

        old_stage = self.current_stage
        self.current_stage = Stage(self.current_stage.value + 1)
        self._save_state()
        new_stage = get_stage(self.current_stage)

        return {
            "status": "advanced",
            "message": f"¡Nyra ha avanzado de '{get_stage(old_stage).name}' a '{new_stage.name}'! 🎉",
            "old_stage": old_stage.value,
            "new_stage": self.current_stage.value,
            "new_stage_name": new_stage.name,
            "new_stage_description": new_stage.description,
            "new_knowledge_count": len(new_stage.knowledge)
        }

    def teach_all_stages(self, db: Session, up_to_stage: int = 4) -> Dict:
        """Enseña todas las etapas hasta un nivel dado"""
        results = []
        original_stage = self.current_stage

        for stage_idx in range(min(up_to_stage + 1, len(COGNITIVE_STAGES))):
            self.current_stage = Stage(stage_idx)
            result = self.teach_full_stage(db)
            results.append({
                "stage": COGNITIVE_STAGES[stage_idx].name,
                "facts_learned": result["facts_learned"]
            })

        self.current_stage = Stage(up_to_stage)
        self._save_state()

        total = db.query(KnowledgeEntry).count()
        return {
            "status": "complete",
            "stages_taught": results,
            "total_facts": total,
            "current_stage": self.current_stage.name
        }

    def _is_learned(self, phrase: str, already_learned: set) -> bool:
        """Verifica si una frase ya fue aprendida"""
        parsed = self.nlp.parse(phrase)
        for fact in parsed.facts:
            key = f"{fact.subject}_{fact.relation}_{fact.obj}"
            if key in already_learned:
                return True
        return False