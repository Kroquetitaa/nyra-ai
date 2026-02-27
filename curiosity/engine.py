import random
from typing import List, Optional, Dict
from sqlalchemy.orm import Session
from core.database import CuriosityLog, ConceptNode
from core.config import settings
from graph.knowledge_graph import KnowledgeGraph
import uuid


class CuriosityEngine:
    """
    El motor de curiosidad de Nyra.
    Genera preguntas inteligentes basadas en lo que no sabe o sabe poco.
    Como un niño curioso que siempre quiere saber más.
    """

    QUESTION_TEMPLATES = {
        "examples": [
            "¿Qué otras cosas son {concept}?",
            "¿Puedes darme más ejemplos de cosas que sean {concept}?",
            "¿Hay algo más que sea {concept}, además de lo que ya sé?",
        ],
        "properties": [
            "¿Qué características tiene {concept}?",
            "¿Cómo es {concept}?",
            "¿Qué más puedes contarme sobre {concept}?",
        ],
        "location": [
            "¿Dónde se puede encontrar {concept}?",
            "¿En qué lugares existe {concept}?",
        ],
        "relation": [
            "¿{concept} está relacionado con alguna otra cosa?",
            "¿{concept} y {related} tienen algo en común?",
            "¿Cuál es la diferencia entre {concept} y {related}?",
        ],
        "verification": [
            "¿Es verdad que {related} también es {concept}?",
            "¿{related} puede ser {concept}?",
            "¿Siempre que algo es {related} también es {concept}?",
        ],
        "curiosity": [
            "¡Acabo de aprender sobre {concept}! ¿Por qué {concept} es así?",
            "Me pregunto... ¿{concept} siempre fue así?",
            "¿Existe algo que sea lo contrario de {concept}?",
        ]
    }

    def __init__(self, knowledge_graph: KnowledgeGraph):
        self.graph = knowledge_graph

    def generate_questions(
        self,
        new_facts: List[Dict],
        db: Session,
        max_questions: int = None
    ) -> List[Dict]:
        max_questions = max_questions or settings.MAX_QUESTIONS_PER_LEARN
        questions = []

        # Conceptos sobre los que ya preguntamos recientemente
        recently_asked = set(
            q.about_concept for q in
            db.query(CuriosityLog)
            .filter_by(answered=False)
            .order_by(CuriosityLog.created_at.desc())
            .limit(10)
            .all()
        )

        for fact in new_facts:
            if len(questions) >= max_questions:
                break

            concept = fact.get("obj", "")
            subject = fact.get("subject", "")

            # Ignorar conceptos vacíos o muy cortos
            if not concept or len(concept) <= 2:
                continue

            # No preguntar sobre algo que ya tiene suficiente info
            concept_node = db.query(ConceptNode).filter_by(name=concept).first()
            has_enough = concept_node and concept_node.example_count >= settings.MIN_EXAMPLES_TO_GENERALIZE

            # No repetir preguntas sobre el mismo concepto
            already_asked = concept in recently_asked or subject in recently_asked

            if not already_asked and not has_enough:
                question = self._ask_for_examples(concept, subject, db)
                if question:
                    questions.append(question)
                    recently_asked.add(concept)
                    continue

            # Buscar conceptos relacionados desconocidos
            related = self.graph.find_similar_concepts(concept)
            unknown_related = [
                r for r in related
                if self.graph.get_concept_confidence(r) < 0.4
                and r not in recently_asked
                and len(r) > 2
            ]
            if unknown_related and not already_asked:
                question = self._ask_about_relation(concept, random.choice(unknown_related), db)
                if question:
                    questions.append(question)

        return questions
   
    def _ask_for_examples(self, concept: str, known_example: str, db: Session) -> Optional[Dict]:
        """Pregunta por más ejemplos de un concepto"""
        templates = self.QUESTION_TEMPLATES["examples"]
        template = random.choice(templates)
        question_text = template.format(concept=concept, example=known_example)

        return self._save_question(
            question_text,
            concept,
            f"Solo conozco {self._count_examples(concept)} ejemplo(s) de '{concept}'",
            db
        )

    def _ask_about_properties(self, concept: str, db: Session) -> Optional[Dict]:
        """Pregunta sobre las propiedades de un concepto"""
        templates = self.QUESTION_TEMPLATES["properties"]
        template = random.choice(templates)
        question_text = template.format(concept=concept)

        return self._save_question(
            question_text,
            concept,
            f"Tengo poca información sobre '{concept}'",
            db
        )

    def _ask_about_relation(self, concept: str, related: str, db: Session) -> Optional[Dict]:
        """Pregunta sobre la relación entre dos conceptos"""
        templates = self.QUESTION_TEMPLATES["relation"]
        template = random.choice(templates)
        question_text = template.format(concept=concept, related=related)

        return self._save_question(
            question_text,
            concept,
            f"No entiendo bien la relación entre '{concept}' y '{related}'",
            db
        )

    def _ask_verification(self, subject: str, concept: str, db: Session) -> Optional[Dict]:
        """Pregunta para verificar si algo es cierto"""
        if not subject or not concept:
            return None
        templates = self.QUESTION_TEMPLATES["verification"]
        template = random.choice(templates)
        question_text = template.format(related=subject, concept=concept)

        return self._save_question(
            question_text,
            concept,
            f"Quiero saber si '{subject}' también es '{concept}'",
            db
        )

    def _save_question(self, question: str, concept: str, reason: str, db: Session) -> Dict:
        """Guarda la pregunta en el log y retorna el dict"""
        log_entry = CuriosityLog(
            id=str(uuid.uuid4()),
            question=question,
            about_concept=concept,
            reason=reason,
            answered=False
        )
        db.add(log_entry)
        db.commit()

        return {
            "id": log_entry.id,
            "question": question,
            "about": concept,
            "reason": reason
        }

    def _count_examples(self, concept: str) -> int:
        """Cuenta cuántos ejemplos conoce Nyra de un concepto"""
        node_data = self.graph.graph.nodes.get(concept, {})
        return node_data.get("example_count", 0)

    def _find_similar_things(self, subject: str, db: Session) -> Optional[str]:
        if not subject:
            return None
        similar_nodes = self.graph.find_similar_concepts(subject)
        if similar_nodes:
            # Filtrar nodos vacíos
            valid = [n for n in similar_nodes if n and len(n) > 1]
            return random.choice(valid) if valid else None
        return None

    def answer_question(self, question_id: str, answer: str, db: Session) -> Dict:
        """
        Procesa la respuesta del usuario a una pregunta de Nyra.
        Esto también genera nuevo conocimiento.
        """
        question_log = db.query(CuriosityLog).filter_by(id=question_id).first()
        if question_log:
            question_log.answered = True
            question_log.answer = answer
            db.commit()

        return {
            "status": "answered",
            "question_id": question_id,
            "answer": answer,
            "message": "¡Gracias! Aprendí algo nuevo con tu respuesta."
        }

    def get_pending_questions(self, db: Session) -> List[Dict]:
        """Retorna preguntas sin responder"""
        pending = db.query(CuriosityLog).filter_by(answered=False).all()
        return [
            {
                "id": q.id,
                "question": q.question,
                "about": q.about_concept,
                "reason": q.reason,
                "created_at": str(q.created_at)
            }
            for q in pending
        ]
