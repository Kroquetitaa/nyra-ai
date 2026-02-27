import spacy
import re
from typing import List, Tuple, Optional
from dataclasses import dataclass
from core.config import settings


@dataclass
class ExtractedFact:
    subject: str
    relation: str
    obj: str
    confidence: float
    raw_text: str


@dataclass
class ParsedInput:
    facts: List[ExtractedFact]
    entities: List[str]
    raw_text: str
    language: str


class NLPEngine:
    """
    Motor NLP de Nyra.
    Extrae entidades, relaciones y atributos de texto en español.
    """

    def __init__(self):
        self.nlp = None
        self._load_model()

        # Patrones de relaciones en español
        self.relation_patterns = [
            # "X es Y" / "X son Y"
            (r"(\w+(?:\s+\w+)*)\s+(?:es|son|era|fue)\s+(\w+(?:\s+\w+)*)", "es"),
            # "X tiene Y"
            (r"(\w+(?:\s+\w+)*)\s+(?:tiene|tienen|tenía)\s+(\w+(?:\s+\w+)*)", "tiene"),
            # "X puede Y"
            (r"(\w+(?:\s+\w+)*)\s+(?:puede|pueden)\s+(\w+(?:\s+\w+)*)", "puede"),
            # "X pertenece a Y"
            (r"(\w+(?:\s+\w+)*)\s+(?:pertenece|pertenecen)\s+a\s+(\w+(?:\s+\w+)*)", "pertenece_a"),
            # "X vive en Y"
            (r"(\w+(?:\s+\w+)*)\s+(?:vive|viven)\s+en\s+(\w+(?:\s+\w+)*)", "vive_en"),
            # "X come Y"
            (r"(\w+(?:\s+\w+)*)\s+(?:come|comen|se alimenta de)\s+(\w+(?:\s+\w+)*)", "come"),
            # "X hace Y"
            (r"(\w+(?:\s+\w+)*)\s+(?:hace|hacen|realiza)\s+(\w+(?:\s+\w+)*)", "hace"),
            # "Y es el color de X" / "el color de X es Y"
            (r"el color de\s+(\w+(?:\s+\w+)*)\s+es\s+(\w+)", "tiene_color"),
        ]

        # Stopwords a ignorar como entidades
        self.stopwords = {
            "el", "la", "los", "las", "un", "una", "unos", "unas",
            "de", "del", "al", "y", "o", "pero", "que", "se", "su",
            "sus", "en", "con", "por", "para", "como", "muy", "más",
            "otro", "otra", "otros", "otras", "este", "esta", "ese",
            "esa", "aquel", "aquella", "mismo", "misma", "cada"
        }

    def _load_model(self):
        try:
            self.nlp = spacy.load(settings.SPACY_MODEL)
            print(f"✅ Modelo spaCy cargado: {settings.SPACY_MODEL}")
        except OSError:
            print(f"⚠️  Modelo {settings.SPACY_MODEL} no encontrado. Descargando...")
            import subprocess
            subprocess.run(["python", "-m", "spacy", "download", settings.SPACY_MODEL])
            self.nlp = spacy.load(settings.SPACY_MODEL)

    def parse(self, text: str) -> ParsedInput:
        """Procesa texto y extrae todos los hechos posibles"""
        text = text.strip().lower()
        facts = []
        entities = []

        # 1. Extracción por patrones de regex
        facts.extend(self._extract_by_patterns(text))

        # 2. Extracción con spaCy si está disponible
        if self.nlp:
            spacy_facts, spacy_entities = self._extract_with_spacy(text)
            facts.extend(spacy_facts)
            entities.extend(spacy_entities)

        # 3. Deduplicar hechos
        facts = self._deduplicate_facts(facts)

        # 4. Extraer entidades únicas de los hechos
        for fact in facts:
            if fact.subject not in entities:
                entities.append(fact.subject)
            if fact.obj not in entities:
                entities.append(fact.obj)

        return ParsedInput(
            facts=facts,
            entities=list(set(entities)),
            raw_text=text,
            language="es"
        )

    def _extract_by_patterns(self, text: str) -> List[ExtractedFact]:
        facts = []

        for pattern, relation in self.relation_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                subject = self._clean_entity(match.group(1))
                obj = self._clean_entity(match.group(2))

                if subject and obj and subject not in self.stopwords:
                    facts.append(ExtractedFact(
                        subject=subject,
                        relation=relation,
                        obj=obj,
                        confidence=0.9,
                        raw_text=text
                    ))

        return facts

    def _extract_with_spacy(self, text: str) -> Tuple[List[ExtractedFact], List[str]]:
        facts = []
        entities = []

        doc = self.nlp(text)

        # Extraer entidades nombradas
        for ent in doc.ents:
            entities.append(ent.text.lower())

        # Analizar dependencias para extraer relaciones
        for token in doc:
            if token.dep_ in ("nsubj", "nsubjpass") and token.head.pos_ == "VERB":
                subject = token.text.lower()
                verb = token.head.text.lower()

                # Buscar objetos del verbo
                for child in token.head.children:
                    if child.dep_ in ("obj", "dobj", "attr", "acomp"):
                        obj = child.text.lower()
                        if subject not in self.stopwords:
                            facts.append(ExtractedFact(
                                subject=subject,
                                relation=verb,
                                obj=obj,
                                confidence=0.8,
                                raw_text=text
                            ))

        return facts, entities

    def _clean_entity(self, text: str) -> str:
        """Limpia y normaliza una entidad"""
        text = text.strip().lower()
        # Eliminar artículos al inicio
        text = re.sub(r'^(el|la|los|las|un|una)\s+', '', text)
        return text.strip()

    def _deduplicate_facts(self, facts: List[ExtractedFact]) -> List[ExtractedFact]:
        """Elimina hechos duplicados, manteniendo el de mayor confianza"""
        seen = {}
        for fact in facts:
            key = (fact.subject, fact.relation, fact.obj)
            if key not in seen or fact.confidence > seen[key].confidence:
                seen[key] = fact
        return list(seen.values())

    def extract_question_intent(self, text: str) -> Optional[dict]:
        """Detecta si el texto es una pregunta y sobre qué"""
        text = text.strip().lower()

        question_patterns = [
            (r"(?:qué|que) es (?:un |una |el |la )?(\w+)", "definition"),
            (r"(?:cómo|como) es (?:el |la |un |una )?(\w+)", "description"),
            (r"(?:cuáles|cuales|qué|que) (?:cosas son|son) (\w+)", "examples"),
            (r"(?:dónde|donde) (?:vive|está|se encuentra) (?:el |la |un |una )?(\w+)", "location"),
            (r"(?:puede|pueden) (?:el |la |un |una )?(\w+) (\w+)", "capability"),
        ]

        for pattern, intent_type in question_patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return {
                    "type": intent_type,
                    "concept": match.group(1),
                    "raw": text
                }

        return None
