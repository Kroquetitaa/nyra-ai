from typing import Dict, List, Optional
from sqlalchemy.orm import Session
from graph.knowledge_graph import KnowledgeGraph
from nlp.engine import NLPEngine
from core.database import KnowledgeEntry


class InferenceEngine:
    """
    Motor de inferencia de Nyra.
    Usa lo que sabe para responder preguntas.
    """

    def __init__(self, knowledge_graph: KnowledgeGraph, nlp_engine: NLPEngine):
        self.graph = knowledge_graph
        self.nlp = nlp_engine

    def answer(self, question: str, db: Session) -> Dict:
        """
        Responde una pregunta usando el conocimiento acumulado.
        """
        question_lower = question.strip().lower()

        # 1. Detectar el intent de la pregunta
        intent = self.nlp.extract_question_intent(question_lower)

        if intent:
            return self._answer_by_intent(intent, db)
        else:
            # Búsqueda general
            return self._general_search(question_lower, db)

    def _answer_by_intent(self, intent: Dict, db: Session) -> Dict:
        """Responde según el tipo de pregunta detectado"""
        concept = intent["concept"]
        intent_type = intent["type"]

        if intent_type == "definition":
            return self._what_is(concept, db)
        elif intent_type == "examples":
            return self._examples_of(concept, db)
        elif intent_type == "description":
            return self._describe(concept, db)
        else:
            return self._general_search(concept, db)

    def _what_is(self, concept: str, db: Session) -> Dict:
        """Responde '¿qué es X?'"""
        facts = self.graph.query(concept, db=db)

        if not facts:
            return self._unknown(concept)

        properties = [f for f in facts if not f.get("inverse")]
        is_a = [f for f in properties if f["relation"] == "es"]

        response_parts = []

        if is_a:
            things = [f["object"] for f in is_a]
            response_parts.append(f"{concept} es {', '.join(things)}")

        other_props = [f for f in properties if f["relation"] != "es"]
        if other_props:
            for prop in other_props[:3]:
                response_parts.append(f"{concept} {prop['relation']} {prop['object']}")

        # Cosas de las que forma parte
        part_of = [f for f in facts if f.get("inverse")]
        if part_of:
            examples = [f["subject"] for f in part_of[:3]]
            response_parts.append(f"Ejemplos de cosas {concept}: {', '.join(examples)}")

        if response_parts:
            confidence = sum(f["confidence"] for f in facts) / len(facts)
            return {
                "answer": ". ".join(response_parts) + ".",
                "confidence": round(confidence, 2),
                "facts_used": len(facts),
                "status": "found"
            }

        return self._unknown(concept)

    def _examples_of(self, concept: str, db: Session) -> Dict:
        """Responde '¿cuáles son ejemplos de X?'"""
        # Buscar cosas que "son" X
        entries = db.query(KnowledgeEntry).filter_by(
            relation="es",
            obj=concept
        ).order_by(KnowledgeEntry.confidence.desc()).all()

        if not entries:
            return self._unknown(concept)

        examples = [e.subject for e in entries]
        answer = f"Ejemplos de {concept} que conozco: {', '.join(examples)}."

        return {
            "answer": answer,
            "confidence": round(sum(e.confidence for e in entries) / len(entries), 2),
            "facts_used": len(entries),
            "status": "found"
        }

    def _describe(self, concept: str, db: Session) -> Dict:
        """Describe un concepto con todo lo que sabe"""
        facts = self.graph.query(concept, db=db)

        if not facts:
            return self._unknown(concept)

        description_parts = []
        for fact in facts[:5]:
            if not fact.get("inverse"):
                description_parts.append(
                    f"{fact['subject']} {fact['relation']} {fact['object']}"
                )

        return {
            "answer": ". ".join(description_parts) + "." if description_parts else f"No tengo mucha información sobre {concept}.",
            "confidence": 0.7,
            "facts_used": len(facts),
            "status": "found"
        }

    def _general_search(self, query: str, db: Session) -> Dict:
        """Búsqueda general en la memoria"""
        # Extraer palabras clave
        words = query.split()
        all_results = []

        for word in words:
            if len(word) > 3:  # Ignorar palabras muy cortas
                results = db.query(KnowledgeEntry).filter(
                    (KnowledgeEntry.subject.contains(word)) |
                    (KnowledgeEntry.obj.contains(word))
                ).all()
                all_results.extend(results)

        if not all_results:
            return self._unknown(query)

        # Construir respuesta
        seen = set()
        response_parts = []
        for entry in all_results[:5]:
            key = (entry.subject, entry.relation, entry.obj)
            if key not in seen:
                seen.add(key)
                response_parts.append(f"{entry.subject} {entry.relation} {entry.obj}")

        return {
            "answer": ". ".join(response_parts) + ".",
            "confidence": 0.6,
            "facts_used": len(seen),
            "status": "found"
        }

    def _unknown(self, concept: str) -> Dict:
        """Respuesta cuando Nyra no sabe"""
        return {
            "answer": f"Todavía no sé nada sobre '{concept}'. ¿Me puedes enseñar?",
            "confidence": 0.0,
            "facts_used": 0,
            "status": "unknown"
        }
