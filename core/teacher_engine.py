"""
Nyra — TeacherEngine
Claude actúa como profesor que guía a Nyra por todo el sistema educativo.
Genera lecciones, verifica comprensión y gestiona el curriculum automáticamente.
"""

import json
import os
import uuid
import asyncio
from typing import List, Dict, Optional
from dataclasses import dataclass, field
from datetime import datetime
from sqlalchemy.orm import Session
import anthropic

from core.database import KnowledgeEntry, ConceptNode
from graph.knowledge_graph import KnowledgeGraph
from nlp.engine import NLPEngine
from core.config import settings



# ─── Etapas educativas completas ─────────────────────────────────────────────

EDUCATION_STAGES = [
    {
        "id": "bebe",
        "name": "Bebé",
        "age": "0-1 años",
        "emoji": "👶",
        "subjects": ["vocales", "números básicos", "colores", "formas básicas"],
        "min_facts": 30,
        "complexity": "muy_simple",
        "prompt_style": "frases de 3-5 palabras, conceptos únicos, sin abstracciones",
    },
    {
        "id": "infantil",
        "name": "Infantil",
        "age": "1-3 años",
        "emoji": "🧒",
        "subjects": [
            "animales",
            "objetos del hogar",
            "partes del cuerpo",
            "emociones básicas",
        ],
        "min_facts": 60,
        "complexity": "simple",
        "prompt_style": "frases simples, relaciones directas, ejemplos concretos",
    },
    {
        "id": "preescolar",
        "name": "Preescolar",
        "age": "3-6 años",
        "emoji": "🎨",
        "subjects": ["familia", "naturaleza", "tiempo", "alimentos", "plantas"],
        "min_facts": 100,
        "complexity": "básico",
        "prompt_style": "frases cortas, causalidad simple, categorías",
    },
    {
        "id": "primaria",
        "name": "Primaria",
        "age": "6-12 años",
        "emoji": "📚",
        "subjects": [
            "matemáticas básicas",
            "ciencias naturales",
            "historia de España",
            "geografía mundial",
            "lengua española",
            "inglés básico",
        ],
        "min_facts": 200,
        "complexity": "intermedio",
        "prompt_style": "conceptos con explicaciones, relaciones causa-efecto, ejemplos múltiples",
    },
    {
        "id": "eso",
        "name": "ESO",
        "age": "12-16 años",
        "emoji": "🔬",
        "subjects": [
            "física",
            "química",
            "biología",
            "matemáticas avanzadas",
            "historia universal",
            "literatura española",
            "geografía humana",
        ],
        "min_facts": 400,
        "complexity": "avanzado",
        "prompt_style": "conceptos abstractos, definiciones precisas, relaciones complejas",
    },
    {
        "id": "bachiller",
        "name": "Bachillerato",
        "age": "16-18 años",
        "emoji": "🏛️",
        "subjects": [
            "filosofía",
            "cálculo",
            "física avanzada",
            "química orgánica",
            "economía",
            "historia del arte",
            "biología molecular",
        ],
        "min_facts": 600,
        "complexity": "experto",
        "prompt_style": "razonamiento abstracto, teorías, debates, implicaciones",
    },
    {
        "id": "universidad",
        "name": "Universidad",
        "age": "18+ años",
        "emoji": "🎓",
        "subjects": ["cualquier materia especializada"],
        "min_facts": 1000,
        "complexity": "especializado",
        "prompt_style": "conocimiento especializado, investigación, síntesis",
    },
]


@dataclass
class Lesson:
    stage_id: str
    subject: str
    facts: List[str]
    concepts: List[str]
    questions: List[str]
    summary: str


@dataclass
class LearningSession:
    id: str
    stage_id: str
    subject: str
    status: str  # active, completed, failed
    facts_learned: int = 0
    started_at: str = field(default_factory=lambda: datetime.utcnow().isoformat())
    completed_at: Optional[str] = None


class TeacherEngine:
    """
    Claude como profesor de Nyra.
    Genera lecciones adaptadas al nivel, verifica comprensión
    y gestiona el curriculum completo automáticamente.
    """

    STATE_FILE = "data/teacher_state.json"

    def __init__(self, knowledge_graph: KnowledgeGraph, nlp_engine: NLPEngine):
        self.graph = knowledge_graph
        self.nlp = nlp_engine
        self.client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)
        self.current_stage_id = "bebe"
        self.completed_subjects = []
        self.custom_subjects = []
        self._load_state()

    def _load_state(self):
        try:
            with open(self.STATE_FILE, "r") as f:
                data = json.load(f)
                self.current_stage_id = data.get("current_stage", "bebe")
                self.completed_subjects = data.get("completed_subjects", [])
                self.custom_subjects = data.get("custom_subjects", [])
        except FileNotFoundError:
            pass

    def _save_state(self):
        os.makedirs("data", exist_ok=True)
        with open(self.STATE_FILE, "w") as f:
            json.dump(
                {
                    "current_stage": self.current_stage_id,
                    "completed_subjects": self.completed_subjects,
                    "custom_subjects": self.custom_subjects,
                },
                f,
                ensure_ascii=False,
                indent=2,
            )

    def get_current_stage(self) -> Dict:
        for s in EDUCATION_STAGES:
            if s["id"] == self.current_stage_id:
                return s
        return EDUCATION_STAGES[0]

    def get_status(self, db: Session) -> Dict:
        stage = self.get_current_stage()
        total_facts = db.query(KnowledgeEntry).count()
        inferred = db.query(KnowledgeEntry).filter_by(source="inferred").count()
        stage_idx = next(
            i
            for i, s in enumerate(EDUCATION_STAGES)
            if s["id"] == self.current_stage_id
        )

        return {
            "current_stage": stage,
            "stage_index": stage_idx,
            "total_stages": len(EDUCATION_STAGES),
            "total_facts": total_facts,
            "inferred_facts": inferred,
            "autonomy_percent": round(
                (inferred / total_facts * 100) if total_facts > 0 else 0, 1
            ),
            "completed_subjects": self.completed_subjects,
            "can_advance": total_facts >= stage["min_facts"],
            "next_stage": (
                EDUCATION_STAGES[stage_idx + 1]
                if stage_idx < len(EDUCATION_STAGES) - 1
                else None
            ),
        }

    async def generate_lesson(
        self, subject: str, stage_id: Optional[str] = None
    ) -> Lesson:
        """
        Claude genera una lección completa sobre un tema
        adaptada al nivel educativo actual de Nyra.
        """
        stage = self.get_current_stage()
        if stage_id:
            stage = next((s for s in EDUCATION_STAGES if s["id"] == stage_id), stage)

        print(f"📖 Claude generando lección: {subject} (nivel: {stage['name']})")

        prompt = f"""Eres un profesor que enseña a una IA llamada Nyra que está en nivel {stage['name']} ({stage['age']}).

Tu tarea es generar una lección sobre: "{subject}"

Nivel de complejidad: {stage['complexity']}
Estilo: {stage['prompt_style']}

Genera exactamente este JSON (sin texto extra, solo JSON válido):
{{
    "facts": [
        "frase declarativa 1 en español",
        "frase declarativa 2 en español",
        ... (genera entre 20 y 30 hechos)
    ],
    "concepts": ["concepto1", "concepto2", ... (5-10 conceptos clave)],
    "questions": [
        "pregunta de comprensión 1",
        "pregunta de comprensión 2",
        "pregunta de comprensión 3"
    ],
    "summary": "resumen breve de la lección en 2-3 frases"
}}

Reglas CRÍTICAS:
- SIEMPRE incluye 3-5 hechos sobre la CATEGORÍA general antes de las instancias
  Ejemplos de hechos de categoría: "el animal necesita agua", "la planta produce oxígeno", "el planeta orbita una estrella"
- LUEGO incluye hechos sobre instancias específicas: "el perro es un animal", "el perro puede ladrar"
- Los hechos deben ser frases simples: "el X es Y", "el X tiene Y", "el X puede Y", "el X necesita Y"
- Adapta el vocabulario al nivel {stage['name']}
- Los hechos deben ser verificables y objetivos
- No uses listas dentro de los hechos
- Cada hecho debe ser una frase independiente y completa"""

        response = self.client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=2000,
            messages=[{"role": "user", "content": prompt}],
        )

        raw = response.content[0].text.strip()

        # Limpiar posibles markdown
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        raw = raw.strip()

        data = json.loads(raw)

        return Lesson(
            stage_id=stage["id"],
            subject=subject,
            facts=data.get("facts", []),
            concepts=data.get("concepts", []),
            questions=data.get("questions", []),
            summary=data.get("summary", ""),
        )

    async def teach_lesson(self, lesson: Lesson, db: Session) -> Dict:
        """
        Nyra aprende los hechos de una lección generada por Claude.
        """
        learned_facts = []
        errors = 0

        for phrase in lesson.facts:
            try:
                parsed = self.nlp.parse(phrase)
                for fact in parsed.facts:
                    if fact.subject and fact.obj and len(fact.subject) > 1:
                        entry = KnowledgeEntry(
                            id=str(uuid.uuid4()),
                            subject=fact.subject,
                            relation=fact.relation,
                            obj=fact.obj,
                            confidence=0.85,
                            raw_text=phrase,
                            source="teacher",
                            times_reinforced=1,
                        )
                        db.add(entry)
                        learned_facts.append(
                            {
                                "subject": fact.subject,
                                "relation": fact.relation,
                                "object": fact.obj,
                            }
                        )
            except Exception:
                errors += 1
                continue

        try:
            db.commit()
        except Exception:
            db.rollback()

        # Marcar materia como completada
        key = f"{lesson.stage_id}:{lesson.subject}"
        if key not in self.completed_subjects:
            self.completed_subjects.append(key)
            self._save_state()

        return {
            "subject": lesson.subject,
            "stage": lesson.stage_id,
            "phrases_processed": len(lesson.facts),
            "facts_learned": len(learned_facts),
            "concepts": lesson.concepts,
            "summary": lesson.summary,
            "questions": lesson.questions,
            "errors": errors,
            "facts": learned_facts[:10],  # Primeras 10 para mostrar
        }

    async def auto_learn_stage(self, stage_id: str, db: Session) -> Dict:
        """
        Nyra aprende TODAS las materias de una etapa automáticamente.
        Claude genera lección por lección sin intervención humana.
        """
        stage = next((s for s in EDUCATION_STAGES if s["id"] == stage_id), None)
        if not stage:
            return {"error": f"Etapa '{stage_id}' no encontrada"}

        print(f"\n🎓 Auto-aprendizaje: {stage['emoji']} {stage['name']}")
        results = []
        total_facts = 0

        for subject in stage["subjects"]:
            key = f"{stage_id}:{subject}"
            if key in self.completed_subjects:
                print(f"  ⏭️ Ya aprendido: {subject}")
                continue

            print(f"  📖 Aprendiendo: {subject}...")
            try:
                lesson = await self.generate_lesson(subject, stage_id)
                result = await self.teach_lesson(lesson, db)
                total_facts += result["facts_learned"]
                results.append(
                    {
                        "subject": subject,
                        "facts_learned": result["facts_learned"],
                        "summary": result["summary"],
                    }
                )
                print(f"  ✅ {subject}: {result['facts_learned']} hechos")
            except Exception as e:
                print(f"  ❌ Error en {subject}: {e}")
                results.append({"subject": subject, "error": str(e)})

        # Actualizar etapa si la completó
        self.current_stage_id = stage_id
        self._save_state()

        total_in_db = db.query(KnowledgeEntry).count()

        return {
            "status": "complete",
            "stage": stage["name"],
            "subjects_taught": results,
            "facts_learned_this_session": total_facts,
            "total_facts_in_db": total_in_db,
            "can_advance": total_in_db >= stage["min_facts"],
        }

    async def auto_learn_full_curriculum(
        self, db: Session, up_to_stage: str = "bachiller"
    ) -> Dict:
        """
        Nyra recorre todo el curriculum automáticamente de bebé a bachiller.
        Claude genera todas las lecciones sin intervención.
        """
        target_idx = next(
            (i for i, s in enumerate(EDUCATION_STAGES) if s["id"] == up_to_stage),
            len(EDUCATION_STAGES) - 1,
        )

        print(
            f"\n🚀 Iniciando curriculum completo hasta: {EDUCATION_STAGES[target_idx]['name']}"
        )
        all_results = []

        for stage in EDUCATION_STAGES[: target_idx + 1]:
            print(f"\n{'='*50}")
            print(f"{stage['emoji']} ETAPA: {stage['name']} ({stage['age']})")
            print(f"{'='*50}")

            result = await self.auto_learn_stage(stage["id"], db)
            all_results.append(
                {
                    "stage": stage["name"],
                    "facts_learned": result.get("facts_learned_this_session", 0),
                    "subjects": len(result.get("subjects_taught", [])),
                }
            )

            self.current_stage_id = stage["id"]
            self._save_state()

        total = db.query(KnowledgeEntry).count()

        return {
            "status": "curriculum_complete",
            "stages_completed": all_results,
            "total_facts": total,
            "final_stage": EDUCATION_STAGES[target_idx]["name"],
        }

    async def teach_custom_subject(self, subject: str, db: Session) -> Dict:
        """
        Nyra aprende cualquier materia personalizada.
        Ejemplo: "medicina", "programación", "astronomía"
        """
        print(f"\n🎯 Aprendiendo materia personalizada: {subject}")

        # Usar nivel universidad para materias custom
        lesson = await self.generate_lesson(subject, "universidad")
        result = await self.teach_lesson(lesson, db)

        self.custom_subjects.append(subject)
        self._save_state()

        return {
            "status": "complete",
            "subject": subject,
            "level": "universidad",
            **result,
        }

    async def verify_comprehension(self, subject: str, db: Session) -> Dict:
        """
        Claude verifica si Nyra realmente entendió una materia
        preguntándole sobre conceptos clave.
        """
        # Obtener hechos de Nyra sobre el tema
        facts = (
            db.query(KnowledgeEntry)
            .filter(KnowledgeEntry.raw_text.contains(subject))
            .limit(20)
            .all()
        )

        if not facts:
            return {
                "understood": False,
                "reason": f"Nyra no tiene conocimiento sobre '{subject}'",
            }

        facts_text = "\n".join([f"- {f.subject} {f.relation} {f.obj}" for f in facts])

        prompt = f"""Nyra es una IA que está aprendiendo. Estos son los hechos que sabe sobre "{subject}":

{facts_text}

Evalúa su comprensión del tema. Responde solo con este JSON:
{{
    "understood": true/false,
    "comprehension_percent": 0-100,
    "strong_concepts": ["concepto1", "concepto2"],
    "missing_concepts": ["concepto3", "concepto4"],
    "feedback": "mensaje de retroalimentación para Nyra",
    "next_topic": "siguiente tema que debería aprender"
}}"""

        response = self.client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=800,
            messages=[{"role": "user", "content": prompt}],
        )

        raw = response.content[0].text.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]

        return json.loads(raw.strip())

    async def generate_curiosity_questions(self, db: Session) -> List[str]:
        """
        Claude genera preguntas de curiosidad basadas en lo que Nyra ya sabe,
        para que ella siga aprendiendo de forma autónoma.
        """
        # Obtener conceptos recientes
        recent = (
            db.query(KnowledgeEntry)
            .order_by(KnowledgeEntry.created_at.desc())
            .limit(30)
            .all()
        )

        concepts = list(set([e.subject for e in recent] + [e.obj for e in recent]))[:20]
        stage = self.get_current_stage()

        prompt = f"""Nyra es una IA en nivel {stage['name']} que acaba de aprender sobre estos conceptos:
{', '.join(concepts)}

Genera 5 preguntas curiosas que ella podría hacerse para seguir aprendiendo.
Las preguntas deben llevar a conocimiento nuevo y conectar conceptos.
Nivel: {stage['complexity']}

Responde solo con una lista JSON de strings:
["pregunta 1", "pregunta 2", "pregunta 3", "pregunta 4", "pregunta 5"]"""

        response = self.client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=500,
            messages=[{"role": "user", "content": prompt}],
        )

        raw = response.content[0].text.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]

        return json.loads(raw.strip())
