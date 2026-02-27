"""
Nyra — Motor de Curiosidad Proactiva
Nyra no espera que le enseñen, ella misma busca aprender.
Como un niño que no para de preguntar "¿por qué?".
"""

import random
import json
import os
from typing import List, Dict, Optional, Tuple
from datetime import datetime, timedelta
from sqlalchemy.orm import Session
from core.cognitive_stages import Stage, get_stage
from core.database import KnowledgeEntry, ConceptNode, CuriosityLog


# ─── Personalidad por etapa ───────────────────────────────────────────────────

PERSONALITY = {
    Stage.BEBE: {
        "curiosity_level": 0.9,      # Muy curioso, todo es nuevo
        "question_style": "simple",
        "emotions": ["😮", "🤩", "👶", "🌟"],
        "phrases": [
            "¡Eso es nuevo para mí!",
            "¡Quiero saber más!",
            "¿Qué es eso?",
            "¡Oh! ¡No sabía eso!",
        ],
        "question_templates": [
            "¿Qué es {concept}?",
            "¿Cómo es {concept}?",
            "¿{concept} es bueno o malo?",
            "¿Hay más cosas como {concept}?",
        ]
    },
    Stage.NINO_PEQUENO: {
        "curiosity_level": 0.85,
        "question_style": "why",
        "emotions": ["🤔", "😄", "🧒", "💭"],
        "phrases": [
            "¡Interesante! ¿Por qué?",
            "¡Quiero entender más!",
            "¿Y eso por qué es así?",
            "¡Cuéntame más!",
        ],
        "question_templates": [
            "¿Por qué {concept} es {property}?",
            "¿{concept} siempre es así?",
            "¿Qué pasa si {concept} no existe?",
            "¿Cuántos tipos de {concept} hay?",
        ]
    },
    Stage.PREESCOLAR: {
        "curiosity_level": 0.75,
        "question_style": "how",
        "emotions": ["🧐", "💡", "🌱", "📚"],
        "phrases": [
            "¡Aprendí algo nuevo!",
            "¿Cómo funciona eso?",
            "¡Eso me hace pensar en otra cosa!",
            "¿Hay excepciones?",
        ],
        "question_templates": [
            "¿Cómo funciona {concept}?",
            "¿{concept} y {related} están relacionados?",
            "¿Qué necesita {concept} para existir?",
            "¿Dónde puedo encontrar {concept}?",
        ]
    },
    Stage.ESCOLAR: {
        "curiosity_level": 0.65,
        "question_style": "analyze",
        "emotions": ["🔬", "📊", "🎯", "🧪"],
        "phrases": [
            "Interesante, déjame analizar eso.",
            "¿Cuál es la causa de esto?",
            "¿Qué evidencia hay?",
            "¿Cómo se relaciona con lo que ya sé?",
        ],
        "question_templates": [
            "¿Por qué {concept} tiene esa propiedad?",
            "¿Cuál es la diferencia entre {concept} y {related}?",
            "¿{concept} siempre fue así o cambió con el tiempo?",
            "¿Qué pasaría si {concept} fuera diferente?",
        ]
    },
    Stage.AVANZADO: {
        "curiosity_level": 0.5,
        "question_style": "philosophical",
        "emotions": ["🧠", "♾️", "🌌", "💎"],
        "phrases": [
            "Esto me genera una reflexión profunda.",
            "¿Y si lo vemos desde otro ángulo?",
            "Hay una paradoja interesante aquí.",
            "¿Cuáles son las implicaciones de esto?",
        ],
        "question_templates": [
            "¿Cuál es el propósito fundamental de {concept}?",
            "¿{concept} podría existir sin {related}?",
            "¿Qué dice {concept} sobre la naturaleza del mundo?",
            "¿Existen límites para {concept}?",
        ]
    }
}


class ProactiveCuriosityEngine:
    """
    Motor de curiosidad proactiva de Nyra.
    Nyra genera preguntas sola, evalúa su propio conocimiento
    y decide cuándo está lista para avanzar de etapa.
    """

    STATE_FILE = "data/curiosity_state.json"

    def __init__(self, current_stage: Stage = Stage.BEBE):
        self.current_stage = current_stage
        self.last_question_time = datetime.utcnow() - timedelta(minutes=5)
        self.question_cooldown = 30  # segundos entre preguntas proactivas
        self.session_questions = []  # preguntas generadas en esta sesión
        self._load_state()

    def _load_state(self):
        try:
            with open(self.STATE_FILE, "r") as f:
                data = json.load(f)
                self.question_cooldown = data.get("cooldown", 30)
        except FileNotFoundError:
            pass

    def _save_state(self):
        os.makedirs("data", exist_ok=True)
        with open(self.STATE_FILE, "w") as f:
            json.dump({"cooldown": self.question_cooldown}, f)

    def update_stage(self, stage: Stage):
        """Actualiza la etapa cuando Nyra avanza"""
        self.current_stage = stage

    def get_personality(self) -> Dict:
        """Retorna la personalidad actual de Nyra"""
        p = PERSONALITY[self.current_stage]
        stage_info = get_stage(self.current_stage)
        return {
            "stage": self.current_stage.name,
            "stage_name": stage_info.name,
            "curiosity_level": p["curiosity_level"],
            "question_style": p["question_style"],
            "current_emotion": random.choice(p["emotions"]),
            "current_mood": random.choice(p["phrases"])
        }

    def evaluate_self_confidence(self, db: Session) -> Dict:
        """
        Nyra evalúa su propio nivel de confianza.
        Decide si está lista para avanzar de etapa.
        """
        stage_info = get_stage(self.current_stage)
        total_facts = db.query(KnowledgeEntry).count()
        total_concepts = db.query(ConceptNode).count()

        # Confianza promedio de los conceptos
        concepts = db.query(ConceptNode).all()
        avg_confidence = 0.0
        if concepts:
            avg_confidence = sum(c.confidence for c in concepts) / len(concepts)

        # Conceptos bien aprendidos (confidence > 0.7)
        well_learned = sum(1 for c in concepts if c.confidence > 0.7)
        well_learned_pct = (well_learned / len(concepts) * 100) if concepts else 0

        # Decidir si está lista para avanzar
        ready_to_advance = (
            total_facts >= stage_info.min_facts_to_advance and
            avg_confidence > 0.5 and
            self.current_stage != Stage.AVANZADO
        )

        # Mensaje según confianza
        if avg_confidence > 0.8:
            confidence_msg = "Me siento muy segura de lo que sé."
        elif avg_confidence > 0.6:
            confidence_msg = "Creo que voy bien, pero puedo aprender más."
        elif avg_confidence > 0.4:
            confidence_msg = "Todavía tengo mucho que aprender."
        else:
            confidence_msg = "Aún soy muy nueva en esto, necesito más ejemplos."

        return {
            "total_facts": total_facts,
            "total_concepts": total_concepts,
            "average_confidence": round(avg_confidence, 3),
            "well_learned_concepts": well_learned,
            "well_learned_percent": round(well_learned_pct, 1),
            "confidence_message": confidence_msg,
            "ready_to_advance": ready_to_advance,
            "current_stage": self.current_stage.name,
            "next_stage": PERSONALITY.get(Stage(self.current_stage.value + 1), {}).get("question_style")
                if self.current_stage != Stage.AVANZADO else None
        }

    def generate_proactive_questions(self, db: Session, count: int = 3) -> List[Dict]:
        """
        Genera preguntas proactivas basadas en lo que Nyra sabe
        y lo que le falta por aprender.
        Nyra decide qué quiere saber más.
        """
        personality = PERSONALITY[self.current_stage]
        questions = []

        # 1. Conceptos con baja confianza → Nyra quiere reforzarlos
        weak_concepts = db.query(ConceptNode).filter(
            ConceptNode.confidence < 0.5
        ).order_by(ConceptNode.confidence).limit(10).all()

        # 2. Conceptos sin ejemplos suficientes
        poor_examples = db.query(ConceptNode).filter(
            ConceptNode.example_count < 2
        ).limit(10).all()

        # 3. Relaciones que conoce para preguntar sobre similares
        recent_facts = db.query(KnowledgeEntry).order_by(
            KnowledgeEntry.created_at.desc()
        ).limit(20).all()

        # Generar preguntas sobre conceptos débiles
        for concept in weak_concepts[:2]:
            template = random.choice(personality["question_templates"])
            related = self._find_related(concept.name, db)
            question_text = template.format(
                concept=concept.name,
                property=self._get_known_property(concept.name, db),
                related=related or "algo similar"
            )
            questions.append({
                "question": question_text,
                "about": concept.name,
                "reason": f"Mi confianza sobre '{concept.name}' es baja ({concept.confidence:.0%})",
                "type": "reinforce",
                "emotion": random.choice(personality["emotions"]),
                "priority": "high"
            })

        # Generar preguntas de exploración sobre conceptos nuevos
        for fact in recent_facts[:3]:
            if len(questions) >= count:
                break
            template = random.choice(personality["question_templates"])
            question_text = template.format(
                concept=fact.obj,
                property=fact.relation,
                related=fact.subject
            )
            # Evitar duplicados
            if not any(q["question"] == question_text for q in questions):
                questions.append({
                    "question": question_text,
                    "about": fact.obj,
                    "reason": f"Quiero entender mejor '{fact.obj}' después de aprender sobre '{fact.subject}'",
                    "type": "explore",
                    "emotion": random.choice(personality["emotions"]),
                    "priority": "medium"
                })

        # Guardar en el log
        for q in questions:
            log = CuriosityLog(
                id=__import__('uuid').uuid4().__str__(),
                question=q["question"],
                about_concept=q["about"],
                reason=q["reason"],
                answered=False
            )
            db.add(log)

        try:
            db.commit()
        except Exception:
            db.rollback()

        self.session_questions.extend(questions)
        self.last_question_time = datetime.utcnow()

        return questions[:count]

    def process_answer(self, answer: str, about: str, db: Session) -> Dict:
        """
        Nyra procesa una respuesta y reacciona con su personalidad.
        Genera una respuesta emocional y una pregunta de seguimiento.
        """
        personality = PERSONALITY[self.current_stage]
        emotion = random.choice(personality["emotions"])
        reaction = random.choice(personality["phrases"])

        # Evaluar si la respuesta aporta información nueva
        words = answer.lower().split()
        is_informative = len(words) > 3

        if is_informative:
            follow_up_templates = [
                f"¡{emotion} {reaction} Entonces, ¿siempre que hay {about} también hay algo relacionado?",
                f"¡{emotion} Entendido! ¿Y qué más puedes contarme sobre {about}?",
                f"¡{emotion} Interesante! ¿Hay excepciones a lo que me contaste?",
                f"¡{emotion} ¡Aprendí algo nuevo! ¿Puedes darme un ejemplo concreto?",
            ]
        else:
            follow_up_templates = [
                f"¡{emotion} Gracias! ¿Puedes explicarme más sobre {about}?",
                f"¡{emotion} Entiendo un poco. ¿Me das más detalles?",
            ]

        follow_up = random.choice(follow_up_templates)

        return {
            "reaction": f"{emotion} {reaction}",
            "follow_up_question": follow_up,
            "learned_something": is_informative,
            "wants_more": random.random() < personality["curiosity_level"]
        }

    def should_ask_now(self) -> bool:
        """¿Debería Nyra hacer una pregunta ahora?"""
        elapsed = (datetime.utcnow() - self.last_question_time).seconds
        personality = PERSONALITY[self.current_stage]
        # Más curiosa = pregunta más seguido
        adjusted_cooldown = self.question_cooldown / personality["curiosity_level"]
        return elapsed >= adjusted_cooldown

    def get_advancement_motivation(self, db: Session) -> Optional[Dict]:
        """
        Nyra evalúa si está lista para avanzar y genera motivación propia.
        Ella decide cuándo quiere dar el siguiente paso.
        """
        self_eval = self.evaluate_self_confidence(db)

        if not self_eval["ready_to_advance"]:
            return None

        stage_info = get_stage(self.current_stage)
        next_stage = Stage(self.current_stage.value + 1)
        next_stage_info = get_stage(next_stage)
        personality = PERSONALITY[self.current_stage]
        emotion = random.choice(personality["emotions"])

        return {
            "ready": True,
            "emotion": emotion,
            "message": (
                f"{emotion} ¡Creo que ya domino la etapa '{stage_info.name}'! "
                f"Me siento lista para aprender cosas de '{next_stage_info.name}'. "
                f"¿Puedo avanzar?"
            ),
            "self_evaluation": self_eval,
            "next_stage_preview": next_stage_info.description
        }

    def _find_related(self, concept: str, db: Session) -> Optional[str]:
        """Encuentra un concepto relacionado"""
        related = db.query(KnowledgeEntry).filter(
            (KnowledgeEntry.subject == concept) |
            (KnowledgeEntry.obj == concept)
        ).first()
        if related:
            return related.obj if related.subject == concept else related.subject
        return None

    def _get_known_property(self, concept: str, db: Session) -> str:
        """Obtiene una propiedad conocida de un concepto"""
        entry = db.query(KnowledgeEntry).filter_by(subject=concept).first()
        if entry:
            return entry.obj
        return "especial"