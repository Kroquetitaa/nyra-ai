"""
Nyra — Motor de Inferencia Lógica v2
Corregido con validación semántica para evitar inferencias incorrectas.

Tipos de inferencia válidos:
1. Transitiva:    perro→es→animal, animal→necesita→agua  ⟹  perro→necesita→agua
2. Herencia:      rosa→es→flor, flor→es→planta          ⟹  rosa→es→planta
3. Generalización: 3+ animales→tiene→patas              ⟹  nuevo_animal→tiene→patas
4. Simetría:      A→similar_a→B                         ⟹  B→similar_a→A

Reglas clave:
- "rojo es color" NO implica que todos los colores sean rojos (dirección incorrecta)
- Solo heredar de CATEGORÍA a INSTANCIA, nunca al revés
- Validar que el sujeto inferido sea una instancia concreta
"""

import uuid
from typing import List, Dict, Tuple, Optional, Set
from dataclasses import dataclass, field
from sqlalchemy.orm import Session
from core.database import KnowledgeEntry, ConceptNode
from graph.knowledge_graph import KnowledgeGraph


@dataclass
class InferredFact:
    subject: str
    relation: str
    obj: str
    confidence: float
    reasoning: str
    based_on: List[str] = field(default_factory=list)


class LogicInferenceEngine:
    """
    Motor de inferencia lógica con validación semántica.
    Distingue entre instancias (perro, rosa) y categorías (animal, planta).
    """

    MIN_CONFIDENCE = 0.45
    MAX_INFERENCES = 100

    # Relaciones que van de categoría a instancia (se pueden heredar)
    INHERITABLE_RELATIONS = {"tiene", "puede", "necesita", "come", "vive_en", "hace", "produce"}

    # Palabras que indican que algo es una CATEGORÍA, no una instancia
    CATEGORY_INDICATORS = {
        "color", "animal", "planta", "objeto", "mueble", "figura", "forma",
        "número", "vocal", "consonante", "estación", "mes", "día", "emoción",
        "sentimiento", "alimento", "fruta", "verdura", "país", "continente",
        "océano", "montaña", "río", "desierto", "arte", "operación",
        # Nuevos — conceptos que genera Claude
        "ser vivo", "mamífero", "reptil", "ave", "insecto", "mineral",
        "elemento", "compuesto", "reacción", "fuerza", "energía", "onda",
        "célula", "órgano", "sistema", "teoría", "concepto", "principio",
        "ley", "fenómeno", "proceso", "estructura", "función", "propiedad",
        "organismo", "especie", "género", "familia", "reino", "planeta",
        "estrella", "galaxia", "átomo", "molécula", "ion", "enzima",
        "nutriente", "vitamina", "mineral", "proteína", "carbohidrato",
        "figura geométrica", "polígono", "sólido", "líquido", "gas",
        "metal", "no metal", "compuesto orgánico", "ácido", "base",
        "institución", "gobierno", "economía", "cultura", "religión",
        "movimiento", "periodo", "civilización", "imperio", "república"
    }

    def __init__(self, knowledge_graph: KnowledgeGraph):
        self.graph = knowledge_graph

    def run_full_inference(self, db: Session) -> Dict:
        """Ejecuta todos los tipos de inferencia."""
        print("🧠 Nyra está razonando sobre lo que sabe...")
        all_inferred = []
        stats = {}

        t = self._infer_transitive(db)
        all_inferred.extend(t)
        stats["transitiva"] = len(t)
        print(f"  → Transitiva: {len(t)}")

        h = self._infer_inheritance(db)
        all_inferred.extend(h)
        stats["herencia"] = len(h)
        print(f"  → Herencia: {len(h)}")

        g = self._infer_generalization(db)
        all_inferred.extend(g)
        stats["generalizacion"] = len(g)
        print(f"  → Generalización: {len(g)}")

        s = self._infer_symmetry(db)
        all_inferred.extend(s)
        stats["simetria"] = len(s)
        print(f"  → Simetría: {len(s)}")

        unique = self._filter_and_deduplicate(all_inferred, db)
        saved = self._save_inferences(unique, db)

        stats["total_generados"] = len(all_inferred)
        stats["unicos_validos"] = len(unique)
        stats["guardados"] = saved

        print(f"✅ {saved} hechos nuevos aprendidos por inferencia")

        return {
            "status": "complete",
            "stats": stats,
            "inferences": [
                {
                    "subject": f.subject,
                    "relation": f.relation,
                    "object": f.obj,
                    "confidence": round(f.confidence, 3),
                    "reasoning": f.reasoning
                }
                for f in unique[:20]
            ]
        }

    def _is_category(self, concept: str, db: Session) -> bool:
        if concept.lower() in self.CATEGORY_INDICATORS:
            return True
        members_count = db.query(KnowledgeEntry).filter_by(
            relation="es", obj=concept
        ).count()
        return members_count >= 2 

    def _infer_transitive(self, db: Session) -> List[InferredFact]:
        """
        A→es→B (instancia→categoría), B→PROP→C ⟹ A→PROP→C
        Solo válido cuando A es instancia y B es categoría.

        Ejemplo correcto:
          perro→es→animal, animal→necesita→agua ⟹ perro→necesita→agua
        Ejemplo incorrecto (evitado):
          rojo→es→color, color→es→rojo ← NO, dirección errónea
        """
        inferred = []
        es_entries = db.query(KnowledgeEntry).filter_by(relation="es").all()

        # Índice: subject → [(rel, obj, id)]
        by_subject = {}
        for e in db.query(KnowledgeEntry).all():
            if e.subject not in by_subject:
                by_subject[e.subject] = []
            by_subject[e.subject].append((e.relation, e.obj, e.id, e.confidence))

        for entry in es_entries:
            A = entry.subject  # instancia (perro)
            B = entry.obj      # categoría (animal)

            # Solo proceder si B es una categoría real
            if not self._is_category(B, db):
                continue

            # Buscar propiedades de B heredables
            if B not in by_subject:
                continue

            for (rel, C, fact_id, conf_bc) in by_subject[B]:
                if rel not in self.INHERITABLE_RELATIONS:
                    continue

                # Evitar que C sea la misma categoría o el mismo sujeto
                if C == A or C == B:
                    continue

                confidence = entry.confidence * conf_bc * 0.82

                if confidence >= self.MIN_CONFIDENCE:
                    inferred.append(InferredFact(
                        subject=A,
                        relation=rel,
                        obj=C,
                        confidence=confidence,
                        reasoning=f"'{A}' es '{B}', y '{B}' {rel} '{C}', por tanto '{A}' {rel} '{C}'",
                        based_on=[entry.id, fact_id]
                    ))

        return inferred

    def _infer_inheritance(self, db: Session) -> List[InferredFact]:
        """
        A→es→B, B→es→C ⟹ A→es→C
        Solo válido cuando B y C son categorías más generales que A.

        Ejemplo correcto:
          rosa→es→flor, flor→es→planta ⟹ rosa→es→planta
        Ejemplo incorrecto (evitado):
          rojo→es→color, color→es→X ← solo si X es más general que color
        """
        inferred = []
        es_entries = db.query(KnowledgeEntry).filter_by(relation="es").all()

        is_a = {}
        for e in es_entries:
            if e.subject not in is_a:
                is_a[e.subject] = []
            is_a[e.subject].append((e.obj, e.confidence, e.id))

        for entry in es_entries:
            A = entry.subject
            B = entry.obj

            # B debe ser categoría para heredar de ella
            if not self._is_category(B, db):
                continue

            if B not in is_a:
                continue

            for (C, conf_bc, id_bc) in is_a[B]:
                if C == A or C == B:
                    continue

                # C debe ser más general que B (más miembros)
                c_members = db.query(KnowledgeEntry).filter_by(relation="es", obj=C).count()
                b_members = db.query(KnowledgeEntry).filter_by(relation="es", obj=B).count()

                # C solo es válido si tiene más miembros que B (es más general)
                if c_members < b_members:
                    continue

                confidence = entry.confidence * conf_bc * 0.88

                if confidence >= self.MIN_CONFIDENCE:
                    inferred.append(InferredFact(
                        subject=A,
                        relation="es",
                        obj=C,
                        confidence=confidence,
                        reasoning=f"'{A}' es '{B}', y '{B}' es '{C}' (categoría más general)",
                        based_on=[entry.id, id_bc]
                    ))

        return inferred

    def _infer_generalization(self, db: Session) -> List[InferredFact]:
        """
        Si 3+ miembros de una categoría comparten una propiedad,
        inferir que nuevos miembros también la tienen.

        Ejemplo:
          perro→tiene→4 patas, gato→tiene→4 patas, vaca→tiene→4 patas
          → todos son animales
          → zebra→es→animal ⟹ zebra→probablemente→tiene→4 patas
        """
        inferred = []

        # Encontrar propiedades comunes de categorías (mín 3 miembros)
        category_properties = self._analyze_category_properties(db, min_members=3, min_freq=0.75)

        es_entries = db.query(KnowledgeEntry).filter_by(relation="es").all()

        for entry in es_entries:
            subject = entry.subject
            category = entry.obj

            if category not in category_properties:
                continue

            for (prop_rel, prop_val, freq) in category_properties[category]:
                # Verificar que el sujeto no tiene ya esta propiedad
                exists = db.query(KnowledgeEntry).filter_by(
                    subject=subject, relation=prop_rel, obj=prop_val
                ).first()
                if exists:
                    continue

                confidence = entry.confidence * freq * 0.70

                if confidence >= self.MIN_CONFIDENCE:
                    inferred.append(InferredFact(
                        subject=subject,
                        relation=prop_rel,
                        obj=prop_val,
                        confidence=confidence,
                        reasoning=f"El {freq:.0%} de '{category}' {prop_rel} '{prop_val}', y '{subject}' es '{category}'",
                        based_on=[entry.id]
                    ))

        return inferred

    def _infer_symmetry(self, db: Session) -> List[InferredFact]:
        """Relaciones simétricas: si A~B entonces B~A"""
        inferred = []
        symmetric = {"similar_a", "relacionado_con", "opuesto_a", "compatible_con", "hermano_de"}

        entries = db.query(KnowledgeEntry).filter(
            KnowledgeEntry.relation.in_(symmetric)
        ).all()

        for entry in entries:
            inferred.append(InferredFact(
                subject=entry.obj,
                relation=entry.relation,
                obj=entry.subject,
                confidence=entry.confidence * 0.95,
                reasoning=f"Simetría: si '{entry.subject}' {entry.relation} '{entry.obj}', entonces viceversa",
                based_on=[entry.id]
            ))

        return inferred

    def _analyze_category_properties(
        self, db: Session, min_members: int = 3, min_freq: float = 0.75
    ) -> Dict:
        """Analiza propiedades comunes de cada categoría."""
        category_members = {}
        for e in db.query(KnowledgeEntry).filter_by(relation="es").all():
            if e.obj not in category_members:
                category_members[e.obj] = []
            category_members[e.obj].append(e.subject)

        category_properties = {}
        for category, members in category_members.items():
            if len(members) < min_members:
                continue

            prop_counts = {}
            for member in members:
                for prop in db.query(KnowledgeEntry).filter(
                    KnowledgeEntry.subject == member,
                    KnowledgeEntry.relation.in_(self.INHERITABLE_RELATIONS)
                ).all():
                    key = (prop.relation, prop.obj)
                    prop_counts[key] = prop_counts.get(key, 0) + 1

            category_properties[category] = []
            for (rel, val), count in prop_counts.items():
                freq = count / len(members)
                if freq >= min_freq:
                    category_properties[category].append((rel, val, freq))

        return category_properties

    def _filter_and_deduplicate(self, inferred: List[InferredFact], db: Session) -> List[InferredFact]:
        """Filtra duplicados, basura y contradicciones."""
        existing = set()
        for e in db.query(KnowledgeEntry).all():
            existing.add((e.subject, e.relation, e.obj))

        unique = []
        seen = set()

        for fact in inferred:
            key = (fact.subject, fact.relation, fact.obj)

            if key in existing or key in seen:
                continue

            # Limpiar sujetos basura del NLP
            if not fact.subject or len(fact.subject) <= 1:
                continue
            if " no" in fact.subject or "otro " in fact.subject:
                continue
            if fact.subject == fact.obj:
                continue
            # No inferir que una instancia "es" otra instancia del mismo nivel
            if fact.relation == "es" and not self._is_category(fact.obj, db):
                continue

            seen.add(key)
            unique.append(fact)

        return sorted(unique, key=lambda x: x.confidence, reverse=True)

    def _save_inferences(self, inferred: List[InferredFact], db: Session) -> int:
        """Guarda inferencias en la base de datos."""
        saved = 0
        for fact in inferred:
            try:
                entry = KnowledgeEntry(
                    id=str(uuid.uuid4()),
                    subject=fact.subject,
                    relation=fact.relation,
                    obj=fact.obj,
                    confidence=fact.confidence,
                    raw_text=fact.reasoning,
                    source="inferred",
                    times_reinforced=1
                )
                db.add(entry)

                if not self.graph.graph.has_edge(fact.subject, fact.obj):
                    self.graph.graph.add_edge(
                        fact.subject, fact.obj,
                        relation=fact.relation,
                        weight=fact.confidence,
                        source="inferred"
                    )
                saved += 1
            except Exception:
                db.rollback()
                continue

        try:
            db.commit()
            self.graph.save()
        except Exception:
            db.rollback()

        return saved

    def explain_reasoning(self, subject: str, relation: str, obj: str, db: Session) -> Optional[str]:
        """Explica por qué Nyra cree algo."""
        entry = db.query(KnowledgeEntry).filter_by(
            subject=subject, relation=relation, obj=obj
        ).first()

        if not entry:
            return None

        sources = {"inferred": "Lo inferí sola", "user": "Me lo enseñaste tú", "document": "Lo leí en un documento"}
        prefix = sources.get(entry.source, "Lo aprendí")
        return f"{prefix}: {entry.raw_text}"

    def get_inference_stats(self, db: Session) -> Dict:
        """Estadísticas de autonomía de Nyra."""
        total = db.query(KnowledgeEntry).count()
        inferred = db.query(KnowledgeEntry).filter_by(source="inferred").count()
        user_taught = db.query(KnowledgeEntry).filter_by(source="user").count()
        from_docs = db.query(KnowledgeEntry).filter_by(source="document").count()
        from_teacher = db.query(KnowledgeEntry).filter_by(source="teacher").count() 
        from_cognitive = db.query(KnowledgeEntry).filter_by(source="cognitive").count()

        autonomy = round((inferred / total * 100) if total > 0 else 0, 1)

        return {
            "total_facts": total,
            "user_taught": user_taught,
            "self_inferred": inferred,
            "from_documents": from_docs,
            "from_cognitive_stages": from_cognitive,
            "autonomy_percent": autonomy,
            "message": f"Nyra generó el {autonomy}% de su conocimiento sola 🧠"
        }