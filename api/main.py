from fastapi import FastAPI, Depends, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional, List
from sqlalchemy.orm import Session
from core.cognitive_engine import CognitiveDevelopmentEngine
from core.config import settings
from core.database import init_db, get_db
from nlp.engine import NLPEngine
from nlp.inference import InferenceEngine
from graph.knowledge_graph import KnowledgeGraph
from curiosity.engine import CuriosityEngine
from memory.system import MemorySystem
from curiosity.proactive import ProactiveCuriosityEngine
from core.cognitive_stages import Stage, get_stage
from core.database import CuriosityLog
from nlp.inference_engine import LogicInferenceEngine
from core.teacher_engine import TeacherEngine, EDUCATION_STAGES
from nlp.semantic_engine import SemanticEmbeddingEngine
import asyncio
from core.interactive_engine import InteractiveLearningEngine
import uuid 


# ─── Inicialización ───────────────────────────────────────────────────────────
app = FastAPI(
    title="Nyra API",
    description="Neural Youth Reasoning Agent - Una IA que aprende como un niño",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Instancias globales (singleton)
nlp_engine = NLPEngine()
knowledge_graph = KnowledgeGraph()
curiosity_engine = CuriosityEngine(knowledge_graph)
inference_engine = InferenceEngine(knowledge_graph, nlp_engine)
memory_system = MemorySystem()
cognitive_engine = CognitiveDevelopmentEngine(nlp_engine, knowledge_graph)
proactive_engine = ProactiveCuriosityEngine()
logic_engine = LogicInferenceEngine(knowledge_graph)
teacher_engine = TeacherEngine(knowledge_graph, nlp_engine)
semantic_engine = SemanticEmbeddingEngine()
interactive_engine = InteractiveLearningEngine(knowledge_graph, nlp_engine)


@app.on_event("startup")
async def startup():
    init_db()
    print("🚀 Nyra está despierta y lista para aprender!")


# ─── Schemas ──────────────────────────────────────────────────────────────────

class LearnRequest(BaseModel):
    text: str
    source: Optional[str] = "user"  # "user", "document", "conversation"


class AskRequest(BaseModel):
    question: str


class AnswerCuriosityRequest(BaseModel):
    question_id: str
    answer: str


class ConversationRequest(BaseModel):
    message: str
    session_id: Optional[str] = None


# ─── Endpoints ────────────────────────────────────────────────────────────────

@app.get("/")
async def root():
    return {
        "name": "Nyra",
        "version": "1.0.0",
        "status": "awake",
        "message": "Hola! Soy Nyra. Estoy lista para aprender. 🧠"
    }


@app.get("/status")
async def status(db: Session = Depends(get_db)):
    """Estado general de Nyra"""
    graph_stats = knowledge_graph.get_stats()
    memory_stats = memory_system.get_stats(db)
    return {
        "status": "online",
        "nyra": "awake",
        "knowledge": graph_stats,
        "memory": memory_stats
    }


@app.post("/learn")
async def learn(request: LearnRequest, db: Session = Depends(get_db)):
    """
    Enseña algo nuevo a Nyra.
    Ejemplo: {"text": "la nieve es blanca y fría"}
    """
    if not request.text.strip():
        raise HTTPException(status_code=400, detail="El texto no puede estar vacío")

    # 1. Procesar el texto con NLP
    parsed = nlp_engine.parse(request.text)

    if not parsed.facts:
        return {
            "status": "no_facts",
            "message": "No pude extraer ningún hecho de ese texto. ¿Puedes ser más específico?",
            "tip": "Intenta frases como 'el sol es amarillo' o 'los perros tienen 4 patas'"
        }

    # 2. Guardar hechos en el grafo
    learned_facts = []
    for fact in parsed.facts:
        entry_id = knowledge_graph.add_fact(fact, db)
        learned_facts.append({
            "id": entry_id,
            "subject": fact.subject,
            "relation": fact.relation,
            "object": fact.obj,
            "confidence": fact.confidence
        })

    # 3. Generar preguntas de curiosidad
    questions = curiosity_engine.generate_questions(learned_facts, db)

    # 4. Registrar en memoria episódica
    episode_id = memory_system.record_episode(
        request.text,
        learned_facts,
        questions,
        db
    )

    return {
        "status": "learned",
        "message": f"¡Aprendí {len(learned_facts)} hecho(s) nuevo(s)!",
        "learned": learned_facts,
        "episode_id": episode_id,
        "curiosity": {
            "questions": questions,
            "message": "Tengo algunas preguntas..." if questions else None
        }
    }


@app.post("/ask")
async def ask(request: AskRequest, db: Session = Depends(get_db)):
    """
    Pregunta algo a Nyra.
    Ejemplo: {"question": "¿qué es la nieve?"}
    """
    if not request.question.strip():
        raise HTTPException(status_code=400, detail="La pregunta no puede estar vacía")

    result = inference_engine.answer(request.question, db)

    return {
        "question": request.question,
        "answer": result["answer"],
        "confidence": result["confidence"],
        "facts_used": result["facts_used"],
        "status": result["status"]
    }


@app.post("/chat")
async def chat(request: ConversationRequest, db: Session = Depends(get_db)):
    """
    Conversación natural con Nyra.
    Detecta si el mensaje es para enseñar o para preguntar.
    """
    message = request.message.strip()

    # Detectar si es pregunta o enseñanza
    is_question = any(message.endswith(c) for c in ["?", "¿"]) or \
                  any(message.lower().startswith(w) for w in [
                      "qué", "que", "cómo", "como", "dónde", "donde",
                      "cuándo", "cuando", "cuál", "cual", "quién", "quien"
                  ])

    if is_question:
        # Modo respuesta
        result = inference_engine.answer(message, db)
        return {
            "mode": "answer",
            "message": result["answer"],
            "confidence": result["confidence"],
            "status": result["status"]
        }
    else:
        # Modo aprendizaje
        parsed = nlp_engine.parse(message)

        if parsed.facts:
            learned_facts = []
            for fact in parsed.facts:
                entry_id = knowledge_graph.add_fact(fact, db)
                learned_facts.append({
                    "subject": fact.subject,
                    "relation": fact.relation,
                    "object": fact.obj
                })

            questions = curiosity_engine.generate_questions(learned_facts, db)
            memory_system.record_episode(message, learned_facts, questions, db)

            response_msg = f"¡Entendido! Aprendí que {learned_facts[0]['subject']} {learned_facts[0]['relation']} {learned_facts[0]['object']}."
            if len(learned_facts) > 1:
                response_msg += f" Y {len(learned_facts) - 1} cosa(s) más."

            return {
                "mode": "learn",
                "message": response_msg,
                "learned": learned_facts,
                "questions": questions
            }
        else:
            return {
                "mode": "confused",
                "message": "No estoy segura de qué aprender de eso. ¿Puedes explicarlo diferente? Por ejemplo: 'el cielo es azul'",
                "learned": []
            }


@app.post("/curiosity/answer")
async def answer_curiosity(request: AnswerCuriosityRequest, db: Session = Depends(get_db)):
    """Responde a una pregunta de curiosidad de Nyra"""
    result = curiosity_engine.answer_question(request.question_id, request.answer, db)

    # También aprender de la respuesta
    parsed = nlp_engine.parse(request.answer)
    if parsed.facts:
        for fact in parsed.facts:
            knowledge_graph.add_fact(fact, db)

    return result


@app.get("/curiosity/pending")
async def get_pending_questions(db: Session = Depends(get_db)):
    """Preguntas pendientes de Nyra"""
    questions = curiosity_engine.get_pending_questions(db)
    return {"questions": questions, "count": len(questions)}


@app.get("/graph")
async def get_graph():
    """Retorna el grafo de conocimiento para visualización"""
    return knowledge_graph.to_json()


@app.get("/graph/stats")
async def get_graph_stats():
    """Estadísticas del grafo"""
    return knowledge_graph.get_stats()


@app.get("/memory/history")
async def get_history(limit: int = 10, db: Session = Depends(get_db)):
    """Historial de aprendizaje de Nyra"""
    return memory_system.get_history(db, limit)


@app.get("/memory/search")
async def search_memory(q: str, db: Session = Depends(get_db)):
    """Busca en la memoria de Nyra"""
    results = memory_system.search_memory(q, db)
    return {"query": q, "results": results, "count": len(results)}


@app.get("/memory/all")
async def get_all_knowledge(db: Session = Depends(get_db)):
    """Todo lo que sabe Nyra"""
    knowledge = memory_system.get_all_knowledge(db)
    return {"knowledge": knowledge, "total": len(knowledge)}


@app.post("/learn/document")
async def learn_from_document(file: UploadFile = File(...), db: Session = Depends(get_db)):
    """Aprende de un documento de texto"""
    if not file.filename.endswith((".txt", ".md")):
        raise HTTPException(status_code=400, detail="Solo se aceptan archivos .txt o .md")

    content = await file.read()
    text = content.decode("utf-8")

    # Procesar por párrafos
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    total_facts = 0
    total_questions = []

    for paragraph in paragraphs[:50]:  # Límite de 50 párrafos
        parsed = nlp_engine.parse(paragraph)
        learned = []
        for fact in parsed.facts:
            knowledge_graph.add_fact(fact, db)
            learned.append({
                "subject": fact.subject,
                "relation": fact.relation,
                "object": fact.obj
            })
            total_facts += 1

        if learned:
            questions = curiosity_engine.generate_questions(learned, db, max_questions=1)
            total_questions.extend(questions)

    memory_system.record_episode(
        f"[Documento: {file.filename}]",
        [{"count": total_facts}],
        total_questions[:5],
        db
    )

    return {
        "status": "learned",
        "document": file.filename,
        "paragraphs_processed": len(paragraphs),
        "facts_learned": total_facts,
        "questions": total_questions[:3]
    }

@app.get("/cognitive/status")
async def cognitive_status(db: Session = Depends(get_db)):
    """Estado cognitivo actual de Nyra"""
    return {
        "stage": cognitive_engine.get_current_stage_info(),
        "progress": cognitive_engine.get_progress(db)
    }

@app.post("/cognitive/teach/batch")
async def teach_batch(db: Session = Depends(get_db)):
    """Enseña un lote de la etapa actual (10 frases)"""
    return cognitive_engine.teach_current_stage(db, batch_size=10)

@app.post("/cognitive/teach/stage")
async def teach_full_stage(db: Session = Depends(get_db)):
    """Enseña toda la etapa actual de golpe"""
    return cognitive_engine.teach_full_stage(db)

@app.post("/cognitive/advance")
async def advance_stage(db: Session = Depends(get_db)):
    result = cognitive_engine.advance_stage(db)
    if result["status"] == "advanced":
        # Sincronizar personalidad
        proactive_engine.update_stage(Stage(result["new_stage"]))
    return result

@app.post("/cognitive/teach/all")
async def teach_all(up_to_stage: int = 4, db: Session = Depends(get_db)):
    """Enseña todas las etapas hasta el nivel indicado (0-4)"""
    return cognitive_engine.teach_all_stages(db, up_to_stage)


@app.get("/nyra/personality")
async def get_personality():
    """Cómo se siente Nyra ahora mismo"""
    return proactive_engine.get_personality()

@app.get("/nyra/self-eval")
async def self_evaluation(db: Session = Depends(get_db)):
    """Nyra evalúa su propio conocimiento"""
    return proactive_engine.evaluate_self_confidence(db)

@app.post("/nyra/curious")
async def get_proactive_questions(count: int = 3, db: Session = Depends(get_db)):
    """Nyra genera preguntas sola sobre lo que quiere aprender"""
    questions = proactive_engine.generate_proactive_questions(db, count)
    personality = proactive_engine.get_personality()
    return {
        "mood": personality["current_mood"],
        "emotion": personality["current_emotion"],
        "questions": questions,
        "curiosity_level": personality["curiosity_level"]
    }

@app.post("/nyra/answer")
async def answer_nyra(body: dict, db: Session = Depends(get_db)):
    """Responde a Nyra y ella reacciona + hace seguimiento"""
    answer = body.get("answer", "")
    about = body.get("about", "")
    question_id = body.get("question_id")

    # Marcar pregunta como respondida
    if question_id:
        q = db.query(CuriosityLog).filter_by(id=question_id).first()
        if q:
            q.answered = True
            q.answer = answer
            db.commit()

    # Aprender de la respuesta
    parsed = nlp_engine.parse(answer)
    learned = []
    for fact in parsed.facts:
        knowledge_graph.add_fact(fact, db)
        learned.append({"subject": fact.subject, "relation": fact.relation, "object": fact.obj})

    # Nyra reacciona
    reaction = proactive_engine.process_answer(answer, about, db)

    # ¿Está lista para avanzar?
    advancement = proactive_engine.get_advancement_motivation(db)

    return {
        "reaction": reaction["reaction"],
        "follow_up": reaction["follow_up_question"],
        "learned": learned,
        "wants_more": reaction["wants_more"],
        "advancement_ready": advancement
    }

@app.get("/nyra/wants-to-advance")
async def wants_to_advance(db: Session = Depends(get_db)):
    """Nyra evalúa si ella misma quiere avanzar de etapa"""
    motivation = proactive_engine.get_advancement_motivation(db)
    if motivation:
        return motivation
    self_eval = proactive_engine.evaluate_self_confidence(db)
    facts_needed = get_stage(proactive_engine.current_stage).min_facts_to_advance
    return {
        "ready": False,
        "message": f"Todavía me falta aprender más. Llevo {self_eval['total_facts']} hechos y necesito {facts_needed}.",
        "self_evaluation": self_eval
    }
    
@app.post("/nyra/think")
async def nyra_think(db: Session = Depends(get_db)):
    """
    Nyra razona sobre todo lo que sabe y genera conocimiento nuevo.
    Llama a esto periódicamente para que Nyra se vuelva más lista sola.
    """
    result = logic_engine.run_full_inference(db)
    return result

@app.get("/nyra/why")
async def why(subject: str, relation: str, obj: str, db: Session = Depends(get_db)):
    """Explica por qué Nyra cree algo"""
    explanation = logic_engine.explain_reasoning(subject, relation, obj, db)
    return {
        "subject": subject,
        "relation": relation,
        "object": obj,
        "explanation": explanation or "No tengo información sobre eso"
    }

@app.get("/nyra/autonomy")
async def autonomy_stats(db: Session = Depends(get_db)):
    """Cuánto conocimiento generó Nyra sola vs lo que le enseñamos"""
    return logic_engine.get_inference_stats(db)

# ── Status del curriculum ──────────────────────────────────────────────────────

@app.get("/teacher/status")
async def teacher_status(db: Session = Depends(get_db)):
    """Estado actual del curriculum de Nyra"""
    return teacher_engine.get_status(db)


@app.get("/teacher/stages")
async def get_stages():
    """Todas las etapas educativas disponibles"""
    return {"stages": EDUCATION_STAGES}


# ── Lección individual ────────────────────────────────────────────────────────

@app.post("/teacher/lesson")
async def teach_lesson(body: dict, db: Session = Depends(get_db)):
    """
    Claude genera y enseña una lección sobre un tema específico.
    body: { "subject": "fotosíntesis", "stage_id": "primaria" (opcional) }
    """
    subject = body.get("subject", "")
    stage_id = body.get("stage_id")

    if not subject:
        raise HTTPException(status_code=400, detail="Falta el campo 'subject'")

    lesson = await teacher_engine.generate_lesson(subject, stage_id)
    result = await teacher_engine.teach_lesson(lesson, db)
    return result


# ── Auto-aprendizaje por etapa ────────────────────────────────────────────────

@app.post("/teacher/auto/stage")
async def auto_learn_stage(body: dict, db: Session = Depends(get_db)):
    """
    Nyra aprende todas las materias de una etapa automáticamente.
    body: { "stage_id": "primaria" }
    """
    stage_id = body.get("stage_id", teacher_engine.current_stage_id)
    return await teacher_engine.auto_learn_stage(stage_id, db)


# ── Curriculum completo automático ───────────────────────────────────────────

@app.post("/teacher/auto/curriculum")
async def auto_curriculum(up_to: str = "bachiller", db: Session = Depends(get_db)):
    """
    Nyra recorre todo el curriculum de bebé a bachiller automáticamente.
    ?up_to=bachiller (o: infantil, preescolar, primaria, eso, bachiller, universidad)
    """
    return await teacher_engine.auto_learn_full_curriculum(db, up_to)


# ── Materia personalizada ─────────────────────────────────────────────────────

@app.post("/teacher/learn")
async def learn_subject(body: dict, db: Session = Depends(get_db)):
    """
    Nyra aprende cualquier materia que le pidas.
    body: { "subject": "medicina", "subject": "astronomía", etc. }
    """
    subject = body.get("subject", "")
    if not subject:
        raise HTTPException(status_code=400, detail="Falta el campo 'subject'")
    return await teacher_engine.teach_custom_subject(subject, db)


# ── Verificación de comprensión ───────────────────────────────────────────────

@app.get("/teacher/verify")
async def verify_comprehension(subject: str, db: Session = Depends(get_db)):
    """Claude verifica si Nyra entendió bien una materia"""
    return await teacher_engine.verify_comprehension(subject, db)


# ── Preguntas de curiosidad con Claude ───────────────────────────────────────

@app.post("/teacher/curiosity")
async def teacher_curiosity(db: Session = Depends(get_db)):
    """Claude genera preguntas de curiosidad para que Nyra siga aprendiendo"""
    questions = await teacher_engine.generate_curiosity_questions(db)
    return {
        "questions": questions,
        "stage": teacher_engine.get_current_stage()["name"]
    }



@app.post("/nyra/semantic/build")
async def build_semantic_index(db: Session = Depends(get_db)):
    """
    Construye el índice semántico — vectoriza todos los conceptos que Nyra conoce.
    Necesario antes de usar cualquier función semántica.
    """
    return semantic_engine.build_index(db)


@app.get("/nyra/semantic/similar")
async def find_similar(concept: str, top_k: int = 10, db: Session = Depends(get_db)):
    """
    Encuentra conceptos similares semánticamente.
    Ejemplo: /nyra/semantic/similar?concept=perro
    """
    if concept.lower() not in semantic_engine.concept_vectors:
        # Intentar generar embedding al vuelo
        vec = semantic_engine.embed_concept(concept)
        semantic_engine.concept_vectors[concept.lower()] = vec

    return {
        "concept": concept,
        "similar": semantic_engine.find_similar(concept, top_k=top_k)
    }


@app.get("/nyra/semantic/analogy")
async def find_analogy(a: str, b: str, c: str):
    """
    Razonamiento por analogía: A es a B como C es a ?
    Ejemplo: /nyra/semantic/analogy?a=perro&b=animal&c=rosa
    """
    return semantic_engine.find_analogies(a, b, c)


@app.get("/nyra/semantic/clusters")
async def get_clusters():
    """
    Grupos de conceptos descubiertos automáticamente por Nyra.
    Sin categorías predefinidas — ella los descubre sola.
    """
    clusters = semantic_engine.detect_clusters(min_cluster_size=3)
    return {
        "total_clusters": len(clusters),
        "clusters": clusters[:20]
    }


@app.get("/nyra/semantic/neighborhood")
async def concept_neighborhood(concept: str, depth: int = 2):
    """
    Mapa semántico de un concepto.
    Ejemplo: /nyra/semantic/neighborhood?concept=agua
    """
    return semantic_engine.get_concept_neighborhood(concept, depth)


@app.post("/nyra/semantic/autolearn")
async def semantic_autolearn(db: Session = Depends(get_db)):
    """
    Ciclo completo de autoaprendizaje semántico.
    Nyra vectoriza, agrupa, infiere y aprende sola.
    Tarda 1-2 minutos la primera vez.
    """
    return await asyncio.get_event_loop().run_in_executor(
        None, semantic_engine.auto_learn_patterns, db
    )


@app.get("/nyra/semantic/stats")
async def semantic_stats(db: Session = Depends(get_db)):
    """Estadísticas del motor semántico"""
    semantic_facts = db.query(KnowledgeEntry).filter_by(source="semantic").count()
    return {
        "concepts_vectorized": len(semantic_engine.concept_vectors),
        "semantic_facts_learned": semantic_facts,
        "model_loaded": semantic_engine._model_loaded,
        "index_built": len(semantic_engine.concept_vectors) > 0
    }


@app.post("/nyra/learn/chat")
async def learning_chat(body: dict, db: Session = Depends(get_db)):
    """
    Conversación interactiva para aprender cualquier tema.
    Nyra hace preguntas, genera curriculum y aprende contigo.

    body: {
        "message": "quiero aprender Python",
        "session_id": "user-123"  (opcional, se genera si no se provee)
    }
    """
    message = body.get("message", "").strip()
    session_id = body.get("session_id", str(uuid.uuid4()))

    if not message:
        raise HTTPException(status_code=400, detail="Falta el campo 'message'")

    result = await interactive_engine.start_learning_conversation(
        message, session_id, db
    )
    result["session_id"] = session_id
    return result


@app.get("/nyra/learn/session/{session_id}")
async def get_session(session_id: str):
    """Estado actual de una sesión de aprendizaje"""
    status = interactive_engine.get_session_status(session_id)
    if not status:
        raise HTTPException(status_code=404, detail="Sesión no encontrada")
    return status


@app.get("/nyra/learn/topics")
async def get_learned_topics():
    """Temas que Nyra ha aprendido de forma interactiva"""
    return {
        "topics": interactive_engine.get_learned_topics(),
        "total": len(interactive_engine.get_learned_topics())
    }


# ── Resolución de problemas ───────────────────────────────────────────────────

@app.post("/nyra/solve")
async def solve_problem(body: dict, db: Session = Depends(get_db)):
    """
    Nyra intenta resolver un problema usando su conocimiento.
    Prueba múltiples enfoques y razona hacia una solución.

    body: { "problem": "¿cómo hago un bucle en Python?" }
    """
    problem = body.get("problem", "").strip()
    if not problem:
        raise HTTPException(status_code=400, detail="Falta el campo 'problem'")

    return await interactive_engine.solve_problem(problem, db)


# ── Pregunta directa con contexto ────────────────────────────────────────────

@app.post("/nyra/ask")
async def ask_nyra(body: dict, db: Session = Depends(get_db)):
    """
    Pregunta directa a Nyra — responde desde su conocimiento aprendido.
    body: { "question": "¿qué es Python?", "session_id": "opcional" }
    """
    question = body.get("question", "").strip()
    session_id = body.get("session_id", "default")

    if not question:
        raise HTTPException(status_code=400, detail="Falta el campo 'question'")

    # Crear sesión temporal si no existe
    if session_id not in interactive_engine.active_sessions:
        interactive_engine.active_sessions[session_id] = {
            "phase": "done",
            "history": [],
            "intent": None,
            "curriculum": None
        }

    result = await interactive_engine._qa_phase(
        question,
        interactive_engine.active_sessions[session_id],
        db
    )
    result["session_id"] = session_id
    return result
