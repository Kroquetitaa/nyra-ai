import json
import uuid
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from datetime import datetime
from sqlalchemy.orm import Session
import anthropic

from core.database import KnowledgeEntry
from core.config import settings
from graph.knowledge_graph import KnowledgeGraph
from nlp.engine import NLPEngine


# ─── Modelos de datos ─────────────────────────────────────────────────────────

@dataclass
class LearningIntent:
    topic: str
    level: str           # principiante, intermedio, avanzado
    goal: str            # qué quiere hacer con ese conocimiento
    subtopics: List[str] # temas específicos dentro del tema
    confirmed: bool = False


@dataclass
class ProblemSolvingAttempt:
    problem: str
    approach: str
    result: str
    success: bool
    confidence: float


@dataclass
class SolutionPath:
    problem: str
    attempts: List[ProblemSolvingAttempt] = field(default_factory=list)
    final_solution: Optional[str] = None
    reasoning_chain: List[str] = field(default_factory=list)


# ─── Motor principal ──────────────────────────────────────────────────────────

class InteractiveLearningEngine:
    """
    Motor de aprendizaje interactivo y resolución de problemas de Nyra.
    """

    SESSION_FILE = "data/learning_sessions.json"

    def __init__(self, knowledge_graph: KnowledgeGraph, nlp_engine: NLPEngine):
        self.graph = knowledge_graph
        self.nlp = nlp_engine
        self.client = anthropic.Anthropic(api_key=settings.ANTHROPIC_API_KEY)
        self.active_sessions = {}   # session_id → estado de conversación
        self.learned_topics = []
        self._load_sessions()

    def _load_sessions(self):
        try:
            with open(self.SESSION_FILE) as f:
                data = json.load(f)
                self.learned_topics = data.get("learned_topics", [])
        except FileNotFoundError:
            pass

    def _save_sessions(self):
        import os; os.makedirs("data", exist_ok=True)
        with open(self.SESSION_FILE, "w") as f:
            json.dump({"learned_topics": self.learned_topics}, f,
                     ensure_ascii=False, indent=2)

    # ─── PARTE 1: Aprendizaje Interactivo ────────────────────────────────────

    async def start_learning_conversation(
        self, user_message: str, session_id: str, db: Session
    ) -> Dict:
        """
        Inicia o continúa una conversación de aprendizaje.
        Nyra hace preguntas para entender qué quieres aprender.
        """
        # Inicializar sesión si no existe
        if session_id not in self.active_sessions:
            self.active_sessions[session_id] = {
                "phase": "discovery",   # discovery → curriculum → learning → done
                "history": [],
                "intent": None,
                "curriculum": None,
                "current_topic_idx": 0
            }

        session = self.active_sessions[session_id]
        session["history"].append({"role": "user", "content": user_message})

        phase = session["phase"]

        if phase == "discovery":
            return await self._discovery_phase(user_message, session, db)
        elif phase == "curriculum":
            return await self._curriculum_phase(user_message, session, db)
        elif phase == "learning":
            return await self._learning_phase(user_message, session, db)
        else:
            return await self._qa_phase(user_message, session, db)

    async def _discovery_phase(self, message: str, session: Dict, db: Session) -> Dict:
        """
        Fase 1: Nyra entiende qué quiere aprender el usuario.
        Hace preguntas inteligentes para personalizar el curriculum.
        """
        history_text = "\n".join([
            f"{m['role'].upper()}: {m['content']}"
            for m in session["history"]
        ])

        prompt = f"""Eres Nyra, una IA curiosa que quiere aprender junto al usuario.
El usuario quiere aprender algo. Tu tarea es entender exactamente qué quiere aprender
para poder preparar un curriculum personalizado.

Conversación hasta ahora:
{history_text}

Analiza si ya tienes suficiente información para crear un curriculum:
- Tema principal (¿qué quiere aprender?)
- Nivel (¿principiante/intermedio/avanzado?)
- Objetivo (¿para qué lo quiere usar?)

Si NO tienes suficiente info, haz 1-2 preguntas específicas para obtenerla.
Si SÍ tienes suficiente info, responde con READY y el JSON del intent.

Responde con este JSON:
{{
    "has_enough_info": true/false,
    "response": "tu respuesta al usuario (si necesitas más info)",
    "questions": ["pregunta 1", "pregunta 2"] (si necesitas más info),
    "intent": {{
        "topic": "tema principal",
        "level": "principiante/intermedio/avanzado",
        "goal": "para qué lo quiere usar",
        "subtopics": ["subtema1", "subtema2", ...]
    }} (solo si has_enough_info es true)
}}"""

        response = self.client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=1000,
            messages=[{"role": "user", "content": prompt}]
        )

        data = self._parse_json(response.content[0].text)

        if data.get("has_enough_info"):
            # Guardar intent y avanzar a fase curriculum
            session["intent"] = data["intent"]
            session["phase"] = "curriculum"
            session["history"].append({
                "role": "assistant",
                "content": f"¡Perfecto! Voy a preparar tu curriculum de {data['intent']['topic']}."
            })

            # Generar curriculum automáticamente
            curriculum = await self._generate_curriculum(data["intent"])
            session["curriculum"] = curriculum

            return {
                "phase": "curriculum_ready",
                "message": f"¡Entendido! He preparado un curriculum completo de **{data['intent']['topic']}** para ti.",
                "intent": data["intent"],
                "curriculum": curriculum,
                "action": "confirm_curriculum"
            }
        else:
            response_text = data.get("response", "")
            if data.get("questions"):
                response_text += "\n\n" + "\n".join(
                    f"• {q}" for q in data["questions"]
                )

            session["history"].append({
                "role": "assistant", "content": response_text
            })

            return {
                "phase": "discovery",
                "message": response_text,
                "action": "answer_questions"
            }

    async def _generate_curriculum(self, intent: Dict) -> Dict:
        """Claude genera un curriculum completo y estructurado."""
        prompt = f"""Genera un curriculum de aprendizaje completo y estructurado para:

Tema: {intent['topic']}
Nivel: {intent['level']}
Objetivo: {intent['goal']}

Responde SOLO con este JSON:
{{
    "title": "título del curriculum",
    "description": "descripción breve",
    "estimated_time": "tiempo estimado",
    "modules": [
        {{
            "id": 1,
            "title": "título del módulo",
            "description": "qué aprenderás",
            "topics": ["tema1", "tema2", "tema3"],
            "difficulty": "básico/intermedio/avanzado"
        }}
    ]
}}

Genera entre 4 y 8 módulos progresivos, de lo más básico a lo más avanzado.
Los topics deben ser conceptos concretos que Nyra puede aprender como hechos."""

        response = self.client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=2000,
            messages=[{"role": "user", "content": prompt}]
        )

        return self._parse_json(response.content[0].text)

    async def _curriculum_phase(self, message: str, session: Dict, db: Session) -> Dict:
        """
        Fase 2: El usuario confirma o ajusta el curriculum.
        Luego Nyra empieza a aprenderlo.
        """
        msg_lower = message.lower()
        confirmed = any(w in msg_lower for w in [
            "sí", "si", "ok", "vale", "adelante", "perfecto",
            "bien", "empezar", "empieza", "start", "yes"
        ])

        if confirmed or "todo" in msg_lower:
            # Iniciar aprendizaje
            session["phase"] = "learning"
            session["current_module_idx"] = 0
            curriculum = session["curriculum"]

            # Nyra aprende el primer módulo
            result = await self._learn_module(
                curriculum["modules"][0],
                session["intent"],
                db
            )

            total_modules = len(curriculum["modules"])
            return {
                "phase": "learning",
                "message": f"¡Empezando! Aprendiendo módulo 1/{total_modules}: **{curriculum['modules'][0]['title']}**",
                "module_result": result,
                "progress": f"1/{total_modules}",
                "action": "continue_learning"
            }
        else:
            # Usuario quiere ajustar
            return {
                "phase": "curriculum",
                "message": "¿Qué te gustaría cambiar del curriculum? Puedo añadir, quitar o modificar módulos.",
                "curriculum": session["curriculum"],
                "action": "adjust_curriculum"
            }

    async def _learning_phase(self, message: str, session: Dict, db: Session) -> Dict:
        """
        Fase 3: Nyra aprende módulo por módulo.
        El usuario puede pausar, preguntar o continuar.
        """
        curriculum = session["curriculum"]
        idx = session.get("current_module_idx", 0)
        modules = curriculum["modules"]

        msg_lower = message.lower()
        continue_words = ["siguiente", "continuar", "más", "adelante", "next", "sigue"]

        if any(w in msg_lower for w in continue_words) or message == "":
            idx += 1
            session["current_module_idx"] = idx

            if idx >= len(modules):
                # Curriculum completo
                session["phase"] = "done"
                topic = session["intent"]["topic"]
                if topic not in self.learned_topics:
                    self.learned_topics.append(topic)
                    self._save_sessions()

                return {
                    "phase": "complete",
                    "message": f"🎓 ¡He aprendido todo sobre **{topic}**! Ahora puedes preguntarme lo que quieras sobre este tema.",
                    "topic": topic,
                    "total_facts": db.query(KnowledgeEntry).count(),
                    "action": "ask_questions"
                }

            # Aprender siguiente módulo
            result = await self._learn_module(modules[idx], session["intent"], db)
            return {
                "phase": "learning",
                "message": f"Módulo {idx+1}/{len(modules)}: **{modules[idx]['title']}**",
                "module_result": result,
                "progress": f"{idx+1}/{len(modules)}",
                "action": "continue_learning"
            }
        else:
            # El usuario tiene una pregunta durante el aprendizaje
            return await self._qa_phase(message, session, db)

    async def _learn_module(self, module: Dict, intent: Dict, db: Session) -> Dict:
        """Nyra aprende un módulo completo del curriculum."""
        prompt = f"""Genera hechos de aprendizaje sobre el módulo: "{module['title']}"
Tema principal: {intent['topic']}
Nivel: {intent.get('level', 'intermedio')}
Topics a cubrir: {', '.join(module.get('topics', []))}

Genera 20-30 hechos concretos en formato:
- "el X es Y"
- "el X tiene Y"  
- "el X puede Y"
- "el X sirve para Y"
- "el X se usa para Y"

Incluye:
1. Definiciones de conceptos clave
2. Propiedades y características
3. Casos de uso prácticos
4. Relaciones entre conceptos

Responde SOLO con JSON:
{{
    "facts": ["hecho1", "hecho2", ...],
    "key_concepts": ["concepto1", "concepto2"],
    "summary": "resumen del módulo"
}}"""

        response = self.client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=2000,
            messages=[{"role": "user", "content": prompt}]
        )

        data = self._parse_json(response.content[0].text)
        facts = data.get("facts", [])

        # Nyra aprende los hechos
        learned = 0
        for phrase in facts:
            try:
                parsed = self.nlp.parse(phrase)
                for fact in parsed.facts:
                    if fact.subject and fact.obj and len(fact.subject) > 1:
                        db.add(KnowledgeEntry(
                            id=str(uuid.uuid4()),
                            subject=fact.subject,
                            relation=fact.relation,
                            obj=fact.obj,
                            confidence=0.88,
                            raw_text=phrase,
                            source="interactive",
                            times_reinforced=1
                        ))
                        learned += 1
            except Exception:
                continue

        try:
            db.commit()
        except Exception:
            db.rollback()

        return {
            "module": module["title"],
            "facts_learned": learned,
            "key_concepts": data.get("key_concepts", []),
            "summary": data.get("summary", "")
        }

    async def _qa_phase(self, question: str, session: Dict, db: Session) -> Dict:
        """
        Nyra responde preguntas usando su conocimiento aprendido.
        Si no sabe algo, lo razona o admite que no lo sabe.
        """
        # Buscar hechos relevantes en la DB
        relevant_facts = self._search_relevant_facts(question, db)

        facts_text = "\n".join([
            f"- {f['subject']} {f['relation']} {f['object']}"
            for f in relevant_facts[:30]
        ])

        intent_context = ""
        if session.get("intent"):
            intent_context = f"El usuario está aprendiendo sobre: {session['intent']['topic']}"

        prompt = f"""Eres Nyra, una IA que responde usando su conocimiento aprendido.

{intent_context}

Conocimiento relevante que tengo:
{facts_text if facts_text else "No tengo información específica sobre esto aún."}

Pregunta del usuario: {question}

Responde de forma clara y útil. Si tienes el conocimiento, úsalo directamente.
Si no tienes suficiente información, dilo honestamente y ofrece lo que sí sabes.
Responde en español de forma natural, no como lista de hechos."""

        response = self.client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=800,
            messages=[{"role": "user", "content": prompt}]
        )

        answer = response.content[0].text.strip()
        session["history"].append({"role": "assistant", "content": answer})

        return {
            "phase": "qa",
            "message": answer,
            "facts_used": len(relevant_facts),
            "action": "continue_conversation"
        }

    # ─── PARTE 2: Resolución de Problemas ────────────────────────────────────

    async def solve_problem(self, problem: str, db: Session) -> Dict:
        """
        Nyra intenta resolver un problema usando su conocimiento.
        Prueba múltiples enfoques y razona hacia una solución.
        """
        print(f"\n🔍 Nyra analizando problema: {problem[:50]}...")

        # 1. Buscar conocimiento relevante
        relevant_facts = self._search_relevant_facts(problem, db)

        # 2. Generar múltiples enfoques
        approaches = await self._generate_approaches(problem, relevant_facts)

        # 3. Evaluar cada enfoque
        solution_path = SolutionPath(problem=problem)
        best_solution = None
        best_confidence = 0

        for approach in approaches[:3]:  # Probar máximo 3 enfoques
            attempt = await self._try_approach(problem, approach, relevant_facts)
            solution_path.attempts.append(attempt)
            solution_path.reasoning_chain.append(
                f"Intenté: {approach['name']} → {'✅' if attempt.success else '❌'} ({attempt.confidence:.0%})"
            )

            if attempt.success and attempt.confidence > best_confidence:
                best_solution = attempt
                best_confidence = attempt.confidence

        # 4. Si ningún enfoque funcionó, intentar síntesis
        if not best_solution:
            synthesis = await self._synthesize_solution(problem, solution_path, relevant_facts)
            solution_path.final_solution = synthesis
            solution_path.reasoning_chain.append(f"Síntesis final: combiné múltiples enfoques")
        else:
            solution_path.final_solution = best_solution.result

        # 5. Aprender de la resolución
        await self._learn_from_solution(problem, solution_path, db)

        return {
            "problem": problem,
            "solution": solution_path.final_solution,
            "reasoning_chain": solution_path.reasoning_chain,
            "approaches_tried": len(solution_path.attempts),
            "confidence": best_confidence if best_solution else 0.5,
            "facts_used": len(relevant_facts),
            "learned_from_solving": True
        }

    async def _generate_approaches(self, problem: str, facts: List[Dict]) -> List[Dict]:
        """Claude genera múltiples enfoques para resolver el problema."""
        facts_text = "\n".join([f"- {f['subject']} {f['relation']} {f['object']}"
                               for f in facts[:20]])

        prompt = f"""Nyra necesita resolver este problema: "{problem}"

Conocimiento disponible:
{facts_text if facts_text else "Conocimiento general"}

Genera 3 enfoques diferentes para resolver este problema.
Responde SOLO con JSON:
{{
    "approaches": [
        {{
            "name": "nombre del enfoque",
            "strategy": "descripción de la estrategia",
            "uses_knowledge": ["concepto1", "concepto2"]
        }}
    ]
}}"""

        response = self.client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=800,
            messages=[{"role": "user", "content": prompt}]
        )

        data = self._parse_json(response.content[0].text)
        return data.get("approaches", [])

    async def _try_approach(
        self, problem: str, approach: Dict, facts: List[Dict]
    ) -> ProblemSolvingAttempt:
        """Nyra intenta resolver el problema con un enfoque específico."""
        facts_text = "\n".join([f"- {f['subject']} {f['relation']} {f['object']}"
                               for f in facts[:20]])

        prompt = f"""Intenta resolver este problema usando el enfoque indicado.

Problema: {problem}
Enfoque: {approach.get('strategy', '')}
Conocimiento disponible:
{facts_text}

Responde SOLO con JSON:
{{
    "success": true/false,
    "result": "la solución o respuesta encontrada",
    "confidence": 0.0-1.0,
    "explanation": "por qué este enfoque funciona o no"
}}"""

        response = self.client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=600,
            messages=[{"role": "user", "content": prompt}]
        )

        data = self._parse_json(response.content[0].text)

        return ProblemSolvingAttempt(
            problem=problem,
            approach=approach.get("name", ""),
            result=data.get("result", ""),
            success=data.get("success", False),
            confidence=data.get("confidence", 0.5)
        )

    async def _synthesize_solution(
        self, problem: str, path: SolutionPath, facts: List[Dict]
    ) -> str:
        """Combina lo aprendido de todos los intentos para una solución final."""
        attempts_text = "\n".join([
            f"- {a.approach}: {a.result} (éxito: {a.success})"
            for a in path.attempts
        ])

        facts_text = "\n".join([f"- {f['subject']} {f['relation']} {f['object']}"
                               for f in facts[:15]])

        prompt = f"""Ningún enfoque individual resolvió completamente este problema.
Sintetiza una solución combinando lo aprendido de todos los intentos.

Problema: {problem}

Intentos realizados:
{attempts_text}

Conocimiento disponible:
{facts_text}

Proporciona la mejor solución posible combinando todos los enfoques.
Sé honesto sobre la certeza de la solución."""

        response = self.client.messages.create(
            model="claude-haiku-4-5-20251001",
            max_tokens=600,
            messages=[{"role": "user", "content": prompt}]
        )

        return response.content[0].text.strip()

    async def _learn_from_solution(
        self, problem: str, path: SolutionPath, db: Session
    ):
        """Nyra aprende de cada problema que resuelve."""
        if not path.final_solution:
            return

        # Extraer hechos de la solución
        try:
            parsed = self.nlp.parse(path.final_solution[:200])
            for fact in parsed.facts:
                if fact.subject and fact.obj and len(fact.subject) > 1:
                    db.add(KnowledgeEntry(
                        id=str(uuid.uuid4()),
                        subject=fact.subject,
                        relation=fact.relation,
                        obj=fact.obj,
                        confidence=0.75,
                        raw_text=f"Aprendido resolviendo: {problem[:100]}",
                        source="problem_solving",
                        times_reinforced=1
                    ))
            db.commit()
        except Exception:
            db.rollback()

    # ─── Utilidades ──────────────────────────────────────────────────────────

    def _search_relevant_facts(self, query: str, db: Session) -> List[Dict]:
        """Busca hechos relevantes para una query."""
        words = [w.lower() for w in query.split() if len(w) > 3]

        relevant = []
        seen = set()

        for word in words[:5]:
            facts = db.query(KnowledgeEntry).filter(
                (KnowledgeEntry.subject.contains(word)) |
                (KnowledgeEntry.obj.contains(word))
            ).limit(20).all()

            for f in facts:
                key = (f.subject, f.relation, f.obj)
                if key not in seen:
                    seen.add(key)
                    relevant.append({
                        "subject": f.subject,
                        "relation": f.relation,
                        "object": f.obj,
                        "confidence": f.confidence
                    })

        return relevant[:40]

    def _parse_json(self, text: str) -> Dict:
        """Parsea JSON limpiando posibles artefactos de markdown."""
        text = text.strip()
        if text.startswith("```"):
            parts = text.split("```")
            for part in parts:
                if part.startswith("json"):
                    text = part[4:].strip()
                    break
                elif "{" in part:
                    text = part.strip()
                    break
        try:
            return json.loads(text)
        except Exception:
            return {}

    def get_learned_topics(self) -> List[str]:
        return self.learned_topics

    def get_session_status(self, session_id: str) -> Optional[Dict]:
        if session_id not in self.active_sessions:
            return None
        s = self.active_sessions[session_id]
        return {
            "phase": s["phase"],
            "intent": s.get("intent"),
            "curriculum": s.get("curriculum"),
            "current_module": s.get("current_module_idx", 0)
        }