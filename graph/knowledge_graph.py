import json
import uuid
import networkx as nx
from typing import List, Dict, Optional, Tuple
from datetime import datetime
from sqlalchemy.orm import Session
from core.database import KnowledgeEntry, ConceptNode
from core.config import settings
from nlp.engine import ExtractedFact


class KnowledgeGraph:
    """
    El grafo de conocimiento de Nyra.
    Almacena todo lo que aprende como nodos y conexiones.
    """

    def __init__(self):
        self.graph = nx.DiGraph()
        self._load_from_file()

    def _load_from_file(self):
        """Carga el grafo desde disco si existe"""
        if settings.GRAPH_PATH.exists():
            try:
                with open(settings.GRAPH_PATH, "r", encoding="utf-8") as f:
                    data = json.load(f)
                self.graph = nx.node_link_graph(data)
                print(f"✅ Grafo cargado: {self.graph.number_of_nodes()} nodos, {self.graph.number_of_edges()} conexiones")
            except Exception as e:
                print(f"⚠️  Error cargando grafo: {e}. Iniciando vacío.")
                self.graph = nx.DiGraph()
        else:
            print("📊 Iniciando grafo de conocimiento vacío")

    def save(self):
        """Guarda el grafo en disco"""
        data = nx.node_link_data(self.graph)
        with open(settings.GRAPH_PATH, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2, default=str)

    def add_fact(self, fact: ExtractedFact, db: Session) -> str:
        """
        Añade un hecho al grafo y a la base de datos.
        Retorna el ID del hecho.
        """
        # 1. Asegurar que los nodos existen
        self._ensure_node(fact.subject, db)
        self._ensure_node(fact.obj, db)

        # 2. Verificar si la relación ya existe
        existing = db.query(KnowledgeEntry).filter_by(
            subject=fact.subject,
            relation=fact.relation,
            obj=fact.obj
        ).first()

        if existing:
            # Reforzar el conocimiento existente
            existing.times_reinforced += 1
            existing.confidence = min(1.0, existing.confidence + 0.1)
            existing.updated_at = datetime.utcnow()
            db.commit()
            entry_id = existing.id
        else:
            # Crear nueva entrada
            entry_id = str(uuid.uuid4())
            entry = KnowledgeEntry(
                id=entry_id,
                subject=fact.subject,
                relation=fact.relation,
                obj=fact.obj,
                confidence=fact.confidence,
                raw_text=fact.raw_text,
                source="user"
            )
            db.add(entry)
            db.commit()

        # 3. Actualizar el grafo en memoria
        if self.graph.has_edge(fact.subject, fact.obj):
            edge_data = self.graph[fact.subject][fact.obj]
            edge_data["weight"] = edge_data.get("weight", 1) + 0.1
            edge_data["times_reinforced"] = edge_data.get("times_reinforced", 1) + 1
        else:
            self.graph.add_edge(
                fact.subject,
                fact.obj,
                relation=fact.relation,
                weight=fact.confidence,
                times_reinforced=1,
                created_at=str(datetime.utcnow())
            )

        # 4. Actualizar contador de ejemplos del concepto objeto
        self._increment_concept_examples(fact.obj, db)

        # 5. Guardar grafo
        self.save()

        return entry_id

    def _ensure_node(self, concept: str, db: Session):
        """Crea un nodo si no existe"""
        if not self.graph.has_node(concept):
            self.graph.add_node(
                concept,
                confidence=0.5,
                example_count=0,
                created_at=str(datetime.utcnow())
            )

        # Sincronizar con DB
        node = db.query(ConceptNode).filter_by(name=concept).first()
        if not node:
            node = ConceptNode(
                id=str(uuid.uuid4()),
                name=concept,
                confidence=0.5,
                example_count=0
            )
            db.add(node)
            db.commit()

    def _increment_concept_examples(self, concept: str, db: Session):
        """Incrementa el contador de ejemplos de un concepto"""
        if self.graph.has_node(concept):
            current = self.graph.nodes[concept].get("example_count", 0)
            self.graph.nodes[concept]["example_count"] = current + 1

            node = db.query(ConceptNode).filter_by(name=concept).first()
            if node:
                node.example_count += 1
                node.confidence = min(1.0, node.confidence + 0.05)
                db.commit()

    def query(self, subject: str, relation: Optional[str] = None, db: Session = None) -> List[Dict]:
        """Consulta el grafo sobre un sujeto"""
        results = []

        if not self.graph.has_node(subject):
            return results

        # Obtener todas las conexiones del nodo
        for neighbor in self.graph.successors(subject):
            edge = self.graph[subject][neighbor]
            if relation is None or edge.get("relation") == relation:
                results.append({
                    "subject": subject,
                    "relation": edge.get("relation", "relacionado_con"),
                    "object": neighbor,
                    "confidence": edge.get("weight", 0.5),
                    "times_reinforced": edge.get("times_reinforced", 1)
                })

        # También buscar donde el sujeto es objeto
        for predecessor in self.graph.predecessors(subject):
            edge = self.graph[predecessor][subject]
            results.append({
                "subject": predecessor,
                "relation": edge.get("relation", "relacionado_con"),
                "object": subject,
                "confidence": edge.get("weight", 0.5),
                "times_reinforced": edge.get("times_reinforced", 1),
                "inverse": True
            })

        return results

    def get_concept_confidence(self, concept: str) -> float:
        """Retorna qué tan bien conoce Nyra un concepto"""
        if not self.graph.has_node(concept):
            return 0.0
        return self.graph.nodes[concept].get("confidence", 0.5)

    def get_weak_concepts(self, threshold: float = None) -> List[Tuple[str, float]]:
        """Retorna conceptos con baja confianza (candidatos para preguntar)"""
        threshold = threshold or settings.CURIOSITY_THRESHOLD
        weak = []
        for node in self.graph.nodes():
            confidence = self.graph.nodes[node].get("confidence", 0.5)
            example_count = self.graph.nodes[node].get("example_count", 0)
            if confidence < threshold or example_count < settings.MIN_EXAMPLES_TO_GENERALIZE:
                weak.append((node, confidence, example_count))
        return sorted(weak, key=lambda x: x[1])

    def find_similar_concepts(self, concept: str) -> List[str]:
        """Encuentra conceptos relacionados con uno dado"""
        related = []
        if self.graph.has_node(concept):
            related.extend(list(self.graph.successors(concept)))
            related.extend(list(self.graph.predecessors(concept)))
        return list(set(related))

    def get_stats(self) -> Dict:
        """Estadísticas del grafo"""
        return {
            "total_nodes": self.graph.number_of_nodes(),
            "total_edges": self.graph.number_of_edges(),
            "concepts": list(self.graph.nodes())[:20],
            "most_connected": sorted(
                self.graph.degree(),
                key=lambda x: x[1],
                reverse=True
            )[:5]
        }

    def to_json(self) -> Dict:
        """Exporta el grafo para visualización en frontend"""
        nodes = []
        edges = []

        for node in self.graph.nodes(data=True):
            name, data = node
            nodes.append({
                "id": name,
                "label": name,
                "confidence": data.get("confidence", 0.5),
                "example_count": data.get("example_count", 0),
                "size": 10 + data.get("example_count", 0) * 5
            })

        for u, v, data in self.graph.edges(data=True):
            edges.append({
                "source": u,
                "target": v,
                "label": data.get("relation", ""),
                "weight": data.get("weight", 0.5),
                "times_reinforced": data.get("times_reinforced", 1)
            })

        return {"nodes": nodes, "edges": edges}
