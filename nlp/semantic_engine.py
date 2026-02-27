"""
Nyra — Motor de Embeddings Semánticos
Nivel 1 del autoaprendizaje neuronal.

Nyra aprende el SIGNIFICADO de las palabras, no solo sus relaciones explícitas.
Usando sentence-transformers para convertir conceptos en vectores matemáticos,
Nyra puede:
1. Encontrar conceptos similares sin que nadie se lo diga
2. Detectar patrones nuevos automáticamente
3. Hacer analogías: "perro es a animal como rosa es a ?"
4. Agrupar conceptos relacionados automáticamente
5. Inferir relaciones por proximidad semántica
"""

import os
import json
import uuid
import numpy as np
from typing import List, Dict, Tuple, Optional
from pathlib import Path
from sqlalchemy.orm import Session

from core.database import KnowledgeEntry, ConceptNode
from core.config import settings


class SemanticEmbeddingEngine:
    """
    Motor de embeddings semánticos de Nyra.
    Transforma conceptos en vectores y razona sobre ellos.
    """

    EMBEDDINGS_FILE = "data/embeddings/concept_vectors.npz"
    INDEX_FILE = "data/embeddings/concept_index.json"

    def __init__(self):
        self.model = None
        self.concept_vectors = {}   # concepto → vector numpy
        self.concept_index = []     # lista ordenada de conceptos
        self._model_loaded = False
        Path("data/embeddings").mkdir(parents=True, exist_ok=True)
        self._load_existing()

    def _load_model(self):
        """Carga el modelo de embeddings (lazy loading)"""
        if self._model_loaded:
            return
        print("🧠 Cargando modelo de embeddings semánticos...")
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")
        self._model_loaded = True
        print("✅ Modelo de embeddings listo")

    def _load_existing(self):
        """Carga embeddings guardados en disco"""
        try:
            if os.path.exists(self.EMBEDDINGS_FILE) and os.path.exists(self.INDEX_FILE):
                data = np.load(self.EMBEDDINGS_FILE)
                with open(self.INDEX_FILE, "r") as f:
                    self.concept_index = json.load(f)
                for i, concept in enumerate(self.concept_index):
                    self.concept_vectors[concept] = data[f"vec_{i}"]
                print(f"📂 Cargados {len(self.concept_vectors)} embeddings guardados")
        except Exception as e:
            print(f"⚠️ No se pudieron cargar embeddings: {e}")

    def _save_embeddings(self):
        """Guarda embeddings en disco"""
        try:
            arrays = {f"vec_{i}": self.concept_vectors[c]
                     for i, c in enumerate(self.concept_index)
                     if c in self.concept_vectors}
            np.savez(self.EMBEDDINGS_FILE, **arrays)
            with open(self.INDEX_FILE, "w") as f:
                json.dump(self.concept_index, f, ensure_ascii=False)
        except Exception as e:
            print(f"⚠️ Error guardando embeddings: {e}")

    def embed_concept(self, concept: str) -> np.ndarray:
        """Convierte un concepto en vector semántico"""
        self._load_model()
        return self.model.encode(concept, normalize_embeddings=True)

    def embed_concepts_batch(self, concepts: List[str]) -> np.ndarray:
        """Convierte una lista de conceptos en vectores (más eficiente)"""
        self._load_model()
        return self.model.encode(concepts, normalize_embeddings=True, show_progress_bar=True)

    def build_index(self, db: Session) -> Dict:
        """
        Construye el índice semántico completo desde la DB.
        Convierte todos los conceptos conocidos en vectores.
        """
        self._load_model()

        # Obtener todos los conceptos únicos
        all_entries = db.query(KnowledgeEntry).all()
        concepts = set()
        for e in all_entries:
            if e.subject and len(e.subject) > 1:
                concepts.add(e.subject.lower().strip())
            if e.obj and len(e.obj) > 1:
                concepts.add(e.obj.lower().strip())

        # Filtrar los que ya tienen embedding
        new_concepts = [c for c in concepts if c not in self.concept_vectors]

        if not new_concepts:
            return {
                "status": "already_indexed",
                "total_concepts": len(self.concept_vectors),
                "message": "Todos los conceptos ya están indexados"
            }

        print(f"🔢 Generando embeddings para {len(new_concepts)} conceptos nuevos...")

        # Generar embeddings en lote
        vectors = self.embed_concepts_batch(new_concepts)

        # Guardar
        for concept, vector in zip(new_concepts, vectors):
            self.concept_vectors[concept] = vector
            if concept not in self.concept_index:
                self.concept_index.append(concept)

        self._save_embeddings()

        return {
            "status": "indexed",
            "new_concepts": len(new_concepts),
            "total_concepts": len(self.concept_vectors),
            "message": f"Nyra ahora entiende semánticamente {len(self.concept_vectors)} conceptos"
        }

    def find_similar(self, concept: str, top_k: int = 10, threshold: float = 0.6) -> List[Dict]:
        """
        Encuentra conceptos similares semánticamente.
        Sin reglas programadas — pura similitud matemática.

        Ejemplo: find_similar("perro") →
          [{"concept": "gato", "similarity": 0.89},
           {"concept": "animal", "similarity": 0.85}, ...]
        """
        if not self.concept_vectors:
            return []

        concept_lower = concept.lower().strip()

        # Generar vector del concepto (o usar el que ya existe)
        if concept_lower in self.concept_vectors:
            query_vec = self.concept_vectors[concept_lower]
        else:
            query_vec = self.embed_concept(concept_lower)

        # Calcular similitud con todos los conceptos
        similarities = []
        for c, vec in self.concept_vectors.items():
            if c == concept_lower:
                continue
            similarity = float(np.dot(query_vec, vec))
            if similarity >= threshold:
                similarities.append({"concept": c, "similarity": round(similarity, 3)})

        return sorted(similarities, key=lambda x: x["similarity"], reverse=True)[:top_k]

    def find_analogies(self, a: str, b: str, c: str, top_k: int = 5) -> List[Dict]:
        """
        Razonamiento por analogía: A es a B como C es a ?
        Usando aritmética vectorial: vec(B) - vec(A) + vec(C)

        Ejemplo: "perro" es a "animal" como "rosa" es a ?
        → "planta" (esperado)
        """
        for concept in [a, b, c]:
            if concept.lower() not in self.concept_vectors:
                return [{"error": f"'{concept}' no tiene embedding aún"}]

        vec_a = self.concept_vectors[a.lower()]
        vec_b = self.concept_vectors[b.lower()]
        vec_c = self.concept_vectors[c.lower()]

        # Aritmética vectorial: B - A + C
        query = vec_b - vec_a + vec_c
        query = query / np.linalg.norm(query)  # normalizar

        results = []
        exclude = {a.lower(), b.lower(), c.lower()}

        for concept, vec in self.concept_vectors.items():
            if concept in exclude:
                continue
            similarity = float(np.dot(query, vec))
            if similarity > 0.4:
                results.append({"concept": concept, "similarity": round(similarity, 3)})

        results = sorted(results, key=lambda x: x["similarity"], reverse=True)[:top_k]

        return {
            "analogy": f"'{a}' es a '{b}' como '{c}' es a...",
            "answers": results,
            "reasoning": f"vec({b}) - vec({a}) + vec({c}) ≈ vec(?)"
        }

    def detect_clusters(self, min_cluster_size: int = 3) -> List[Dict]:
        """
        Detecta grupos de conceptos relacionados automáticamente.
        Sin categorías predefinidas — Nyra descubre sus propias categorías.

        Ejemplo de clusters que podría descubrir:
        - Cluster 1: perro, gato, caballo, vaca (animales domésticos)
        - Cluster 2: manzana, pera, naranja, fresa (frutas)
        - Cluster 3: fuerza, energía, masa, velocidad (física)
        """
        if len(self.concept_vectors) < min_cluster_size * 2:
            return []

        from sklearn.cluster import KMeans
        from sklearn.preprocessing import normalize

        concepts = list(self.concept_vectors.keys())
        vectors = np.array([self.concept_vectors[c] for c in concepts])

        # Número óptimo de clusters (heurística)
        n_clusters = max(3, min(len(concepts) // 5, 30))

        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(vectors)

        # Agrupar conceptos por cluster
        clusters = {}
        for concept, label in zip(concepts, labels):
            if label not in clusters:
                clusters[label] = []
            clusters[label].append(concept)

        # Filtrar clusters pequeños y encontrar nombre representativo
        result = []
        for label, members in clusters.items():
            if len(members) < min_cluster_size:
                continue

            # El concepto más cercano al centroide es el "representante"
            centroid = kmeans.cluster_centers_[label]
            centroid = centroid / np.linalg.norm(centroid)

            best_concept = max(
                members,
                key=lambda c: float(np.dot(self.concept_vectors[c], centroid))
            )

            result.append({
                "cluster_id": int(label),
                "representative": best_concept,
                "members": sorted(members),
                "size": len(members)
            })

        return sorted(result, key=lambda x: x["size"], reverse=True)

    def infer_relations_by_similarity(self, db: Session, threshold: float = 0.75) -> List[Dict]:
        """
        Infiere relaciones nuevas basándose en similitud semántica.
        Si A y B son muy similares semánticamente, probablemente comparten propiedades.

        Esta es la magia: Nyra descubre relaciones que nadie le enseñó.
        """
        if not self.concept_vectors:
            return []

        inferred = []
        all_entries = db.query(KnowledgeEntry).all()

        # Índice de propiedades por concepto
        concept_properties = {}
        for e in all_entries:
            if e.subject not in concept_properties:
                concept_properties[e.subject] = []
            concept_properties[e.subject].append((e.relation, e.obj))

        # Para cada concepto, buscar similares y transferir propiedades
        processed = set()
        for concept in list(self.concept_vectors.keys())[:100]:  # limitar
            similar = self.find_similar(concept, top_k=5, threshold=threshold)

            for sim_item in similar:
                sim_concept = sim_item["concept"]
                pair = tuple(sorted([concept, sim_concept]))

                if pair in processed:
                    continue
                processed.add(pair)

                # Transferir propiedades del similar al concepto
                if sim_concept in concept_properties:
                    for (rel, obj) in concept_properties[sim_concept]:
                        # Verificar que no existe ya
                        exists = db.query(KnowledgeEntry).filter_by(
                            subject=concept, relation=rel, obj=obj
                        ).first()

                        if not exists and rel in {"es", "tiene", "puede", "necesita"}:
                            confidence = sim_item["similarity"] * 0.65
                            if confidence >= 0.45:
                                inferred.append({
                                    "subject": concept,
                                    "relation": rel,
                                    "object": obj,
                                    "confidence": round(confidence, 3),
                                    "reasoning": f"'{concept}' es semánticamente similar a '{sim_concept}' ({sim_item['similarity']:.0%}), que {rel} '{obj}'"
                                })

        return inferred[:50]

    def save_semantic_inferences(self, inferences: List[Dict], db: Session) -> int:
        """Guarda las inferencias semánticas en la DB"""
        saved = 0
        for inf in inferences:
            try:
                entry = KnowledgeEntry(
                    id=str(uuid.uuid4()),
                    subject=inf["subject"],
                    relation=inf["relation"],
                    obj=inf["object"],
                    confidence=inf["confidence"],
                    raw_text=inf["reasoning"],
                    source="semantic",
                    times_reinforced=1
                )
                db.add(entry)
                saved += 1
            except Exception:
                db.rollback()
                continue

        try:
            db.commit()
        except Exception:
            db.rollback()

        return saved

    def get_concept_neighborhood(self, concept: str, depth: int = 2) -> Dict:
        """
        Mapa semántico de un concepto — todos los conceptos relacionados
        hasta N niveles de profundidad.

        Visualiza cómo Nyra entiende un concepto y sus conexiones.
        """
        if concept.lower() not in self.concept_vectors:
            return {"error": f"'{concept}' no tiene embedding"}

        neighborhood = {concept: 1.0}
        frontier = [concept]

        for _ in range(depth):
            next_frontier = []
            for c in frontier:
                similar = self.find_similar(c, top_k=5, threshold=0.65)
                for item in similar:
                    nc = item["concept"]
                    if nc not in neighborhood:
                        neighborhood[nc] = item["similarity"]
                        next_frontier.append(nc)
            frontier = next_frontier[:10]  # limitar expansión

        return {
            "center": concept,
            "neighborhood": [
                {"concept": c, "relevance": round(r, 3)}
                for c, r in sorted(neighborhood.items(), key=lambda x: x[1], reverse=True)
                if c != concept
            ],
            "total_connected": len(neighborhood) - 1
        }

    def auto_learn_patterns(self, db: Session) -> Dict:
        """
        Ciclo completo de autoaprendizaje semántico:
        1. Construye índice de todos los conceptos
        2. Detecta clusters automáticamente
        3. Infiere relaciones por similitud
        4. Guarda todo en la DB

        Este es el corazón del autoaprendizaje de Nyra.
        """
        print("\n🧠 Iniciando autoaprendizaje semántico...")

        # 1. Construir índice
        index_result = self.build_index(db)
        print(f"  ✅ Índice: {index_result['total_concepts']} conceptos vectorizados")

        # 2. Detectar clusters
        clusters = self.detect_clusters(min_cluster_size=3)
        print(f"  ✅ Clusters: {len(clusters)} grupos descubiertos")

        # 3. Inferir relaciones semánticas
        inferences = self.infer_relations_by_similarity(db, threshold=0.75)
        print(f"  ✅ Inferencias semánticas: {len(inferences)} candidatas")

        # 4. Guardar inferencias válidas
        saved = self.save_semantic_inferences(inferences, db)
        print(f"  ✅ Guardadas: {saved} nuevas relaciones")

        total = db.query(KnowledgeEntry).count()

        return {
            "status": "complete",
            "index": index_result,
            "clusters_found": len(clusters),
            "top_clusters": clusters[:5],
            "semantic_inferences": saved,
            "total_facts": total,
            "message": f"Nyra descubrió {len(clusters)} grupos de conceptos y {saved} relaciones nuevas sola 🧠"
        }