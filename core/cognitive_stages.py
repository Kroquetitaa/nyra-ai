"""
Nyra — Sistema de Desarrollo Cognitivo
Como un niño que aprende por etapas, de lo más simple a lo más complejo.
"""

from enum import Enum
from dataclasses import dataclass, field
from typing import List, Dict, Optional


class Stage(Enum):
    BEBE = 0          # Vocales, números, colores
    NINO_PEQUENO = 1  # Objetos, animales, formas
    PREESCOLAR = 2    # Familia, comida, naturaleza
    ESCOLAR = 3       # Matemáticas, geografía, ciencias
    AVANZADO = 4      # Conceptos abstractos, historia


@dataclass
class CognitiveStage:
    stage: Stage
    name: str
    age_equiv: str
    description: str
    min_facts_to_advance: int
    knowledge: List[str]  # Frases que aprende en esta etapa


# ─── ETAPA 0: BEBÉ ────────────────────────────────────────────────────────────
STAGE_BEBE = CognitiveStage(
    stage=Stage.BEBE,
    name="Bebé",
    age_equiv="0-12 meses",
    description="Aprendiendo los conceptos más básicos del mundo",
    min_facts_to_advance=20,
    knowledge=[
        # Vocales
        "la a es una vocal",
        "la e es una vocal",
        "la i es una vocal",
        "la o es una vocal",
        "la u es una vocal",
        "las vocales son a e i o u",

        # Consonantes básicas
        "la b es una consonante",
        "la m es una consonante",
        "la p es una consonante",
        "la s es una consonante",
        "la t es una consonante",

        # Números básicos
        "el uno es un número",
        "el dos es un número",
        "el tres es un número",
        "el cuatro es un número",
        "el cinco es un número",
        "el seis es un número",
        "el siete es un número",
        "el ocho es un número",
        "el nueve es un número",
        "el diez es un número",

        # Colores primarios
        "el rojo es un color",
        "el azul es un color",
        "el amarillo es un color",
        "el verde es un color",
        "el negro es un color",
        "el blanco es un color",
        "el naranja es un color",
        "el rosa es un color",
        "el morado es un color",

        # Conceptos muy básicos
        "el sol es grande",
        "el sol es amarillo",
        "la luna es blanca",
        "el cielo es azul",
        "el agua es transparente",
        "el fuego es rojo",
        "el fuego es caliente",
        "la nieve es blanca",
        "la nieve es fría",
        "la hierba es verde",
    ]
)

# ─── ETAPA 1: NIÑO PEQUEÑO ────────────────────────────────────────────────────
STAGE_NINO_PEQUENO = CognitiveStage(
    stage=Stage.NINO_PEQUENO,
    name="Niño pequeño",
    age_equiv="1-3 años",
    description="Descubriendo objetos, animales y formas",
    min_facts_to_advance=50,
    knowledge=[
        # Animales básicos
        "el perro es un animal",
        "el perro puede ladrar",
        "el perro tiene cuatro patas",
        "el gato es un animal",
        "el gato puede maullar",
        "el gato tiene cuatro patas",
        "el pájaro es un animal",
        "el pájaro puede volar",
        "el pájaro tiene dos alas",
        "el pez es un animal",
        "el pez vive en el agua",
        "el pez puede nadar",
        "la vaca es un animal",
        "la vaca puede mugir",
        "la vaca da leche",
        "el caballo es un animal",
        "el caballo puede correr",
        "el elefante es un animal",
        "el elefante es grande",
        "el ratón es un animal",
        "el ratón es pequeño",
        "el conejo es un animal",
        "el conejo tiene orejas largas",
        "el león es un animal",
        "el león vive en África",
        "la serpiente es un animal",
        "la serpiente no tiene patas",

        # Formas geométricas
        "el círculo es una figura",
        "el cuadrado es una figura",
        "el triángulo es una figura",
        "el rectángulo es una figura",
        "el círculo es redondo",
        "el cuadrado tiene cuatro lados iguales",
        "el triángulo tiene tres lados",
        
      "el animal necesita agua",
"el animal necesita comida",
"el animal puede moverse",
"la planta necesita luz solar",
"la planta necesita agua",
"la planta produce oxígeno",
"el mueble es un objeto",
"el río tiene agua dulce",
"la fruta tiene vitaminas",
"la verdura tiene vitaminas",

        # Objetos del hogar
        "la mesa es un mueble",
        "la silla es un mueble",
        "la cama es un mueble",
        "el sofá es un mueble",
        "la puerta es parte de la casa",
        "la ventana es parte de la casa",
        "el libro tiene páginas",
        "el lápiz sirve para escribir",
        "el vaso sirve para beber",
        "el plato sirve para comer",
        "la cuchara sirve para comer",
        "el tenedor sirve para comer",
        "el cuchillo sirve para cortar",

        # Partes del cuerpo
        "la cabeza es parte del cuerpo",
        "los ojos sirven para ver",
        "la nariz sirve para oler",
        "la boca sirve para comer",
        "las orejas sirven para escuchar",
        "las manos sirven para tocar",
        "los pies sirven para caminar",
        "el corazón es parte del cuerpo",
        "el corazón bombea sangre",
    ]
)

# ─── ETAPA 2: PREESCOLAR ──────────────────────────────────────────────────────
STAGE_PREESCOLAR = CognitiveStage(
    stage=Stage.PREESCOLAR,
    name="Preescolar",
    age_equiv="3-5 años",
    description="Aprendiendo sobre familia, naturaleza y tiempo",
    min_facts_to_advance=80,
    knowledge=[
        # Familia
        "la madre es parte de la familia",
        "el padre es parte de la familia",
        "el hermano es parte de la familia",
        "la hermana es parte de la familia",
        "el abuelo es parte de la familia",
        "la abuela es parte de la familia",

        # Comida
        "la manzana es una fruta",
        "el plátano es una fruta",
        "la naranja es una fruta",
        "la fresa es una fruta",
        "la uva es una fruta",
        "la zanahoria es una verdura",
        "la lechuga es una verdura",
        "el tomate es una verdura",
        "el brócoli es una verdura",
        "el pan es un alimento",
        "la leche es un alimento",
        "el huevo es un alimento",
        "el arroz es un alimento",
        "la pasta es un alimento",
        "el queso es un alimento",

        # Naturaleza
        "el árbol es una planta",
        "el árbol tiene raíces",
        "el árbol tiene hojas",
        "la flor es una planta",
        "la rosa es una flor",
        "el mar es grande",
        "el mar tiene agua salada",
        "el río tiene agua dulce",
        "la montaña es alta",
        "el desierto es seco",
        "la lluvia es agua",
        "el viento es aire en movimiento",
        "el arcoíris tiene siete colores",

        # Tiempo
        "el lunes es un día",
        "el martes es un día",
        "el miércoles es un día",
        "el jueves es un día",
        "el viernes es un día",
        "el sábado es un día",
        "el domingo es un día",
        "enero es un mes",
        "febrero es un mes",
        "marzo es un mes",
        "abril es un mes",
        "mayo es un mes",
        "junio es un mes",
        "julio es un mes",
        "agosto es un mes",
        "septiembre es un mes",
        "octubre es un mes",
        "noviembre es un mes",
        "diciembre es un mes",
        "la primavera es una estación",
        "el verano es una estación",
        "el otoño es una estación",
        "el invierno es una estación",
        "el verano es caluroso",
        "el invierno es frío",

        # Emociones
        "la alegría es una emoción",
        "la tristeza es una emoción",
        "el miedo es una emoción",
        "el amor es una emoción",
        "la sorpresa es una emoción",
        "el enojo es una emoción",
    ]
)

# ─── ETAPA 3: ESCOLAR ─────────────────────────────────────────────────────────
STAGE_ESCOLAR = CognitiveStage(
    stage=Stage.ESCOLAR,
    name="Escolar",
    age_equiv="5-10 años",
    description="Matemáticas, geografía y ciencias básicas",
    min_facts_to_advance=120,
    knowledge=[
        # Matemáticas
        "la suma es una operación matemática",
        "la resta es una operación matemática",
        "la multiplicación es una operación matemática",
        "la división es una operación matemática",
        "el cero es un número",
        "los números pares son divisibles entre dos",
        "los números impares no son divisibles entre dos",
        "un triángulo tiene tres ángulos",
        "un cuadrado tiene cuatro ángulos iguales",
        "el perímetro es la distancia alrededor de una figura",
        "el área es el espacio dentro de una figura",

        # Geografía
        "España es un país",
        "España está en Europa",
        "Madrid es la capital de España",
        "Francia es un país",
        "Francia está en Europa",
        "París es la capital de Francia",
        "México es un país",
        "México está en América",
        "Ciudad de México es la capital de México",
        "Brasil es un país",
        "Brasil está en América del Sur",
        "el Amazonas es un río",
        "el Everest es una montaña",
        "el Everest es la montaña más alta del mundo",
        "el Sahara es un desierto",
        "el Pacífico es un océano",
        "el Atlántico es un océano",
        "África es un continente",
        "Europa es un continente",
        "Asia es un continente",
        "América es un continente",
        "Oceanía es un continente",

        # Ciencias
        "el sol es una estrella",
        "la tierra es un planeta",
        "la luna es un satélite",
        "el sistema solar tiene ocho planetas",
        "Mercurio es el planeta más cercano al sol",
        "la gravedad atrae los objetos hacia la tierra",
        "el oxígeno es necesario para respirar",
        "las plantas producen oxígeno",
        "las plantas necesitan luz solar",
        "las plantas necesitan agua",
        "los animales necesitan agua para vivir",
        "el agua se congela a cero grados",
        "el agua hierve a cien grados",
        "el hielo es agua en estado sólido",
        "el vapor es agua en estado gaseoso",
        "la electricidad es una forma de energía",
        "el sonido viaja en ondas",
        "la luz viaja muy rápido",

        # Historia básica
        "los dinosaurios vivieron hace millones de años",
        "los dinosaurios se extinguieron",
        "los egipcios construyeron las pirámides",
        "los romanos construyeron el Coliseo",
        "Cristóbal Colón llegó a América en 1492",
        "la imprenta fue inventada por Gutenberg",
        "la revolución industrial cambió el mundo",
        
       "el planeta orbita el sol",
"el país tiene capital",
"el océano tiene agua salada",
"la montaña tiene cumbre",
    ]
)

# ─── ETAPA 4: AVANZADO ────────────────────────────────────────────────────────
STAGE_AVANZADO = CognitiveStage(
    stage=Stage.AVANZADO,
    name="Avanzado",
    age_equiv="10+ años",
    description="Conceptos abstractos, filosofía y conocimiento complejo",
    min_facts_to_advance=200,
    knowledge=[
        # Ciencia avanzada
        "el ADN contiene información genética",
        "las células son la unidad básica de la vida",
        "la evolución explica la diversidad de la vida",
        "Darwin propuso la teoría de la evolución",
        "los átomos forman la materia",
        "los electrones rodean el núcleo del átomo",
        "la energía no se crea ni se destruye",
        "Einstein desarrolló la teoría de la relatividad",
        "la velocidad de la luz es de 300000 km por segundo",
        "los agujeros negros tienen gravedad extrema",

        # Filosofía y conceptos abstractos
        "la filosofía estudia el conocimiento",
        "la ética estudia el bien y el mal",
        "la lógica estudia el razonamiento",
        "la democracia es un sistema de gobierno",
        "la libertad es un derecho humano",
        "la justicia busca la equidad",
        "la empatía es entender los sentimientos de otros",

        # Tecnología
        "la inteligencia artificial aprende de datos",
        "el internet conecta computadoras en todo el mundo",
        "los algoritmos son instrucciones para resolver problemas",
        "la programación permite crear software",
        "los robots pueden automatizar tareas",
        "la energía solar viene del sol",
        "la energía eólica viene del viento",

        # Arte y cultura
        "la música es un arte",
        "la pintura es un arte",
        "la literatura es un arte",
        "el cine es un arte",
        "Shakespeare fue un escritor famoso",
        "Mozart fue un compositor famoso",
        "Leonardo da Vinci fue un artista y científico",
    ]
)


# ─── MAPA COMPLETO ────────────────────────────────────────────────────────────
COGNITIVE_STAGES = [
    STAGE_BEBE,
    STAGE_NINO_PEQUENO,
    STAGE_PREESCOLAR,
    STAGE_ESCOLAR,
    STAGE_AVANZADO,
]


def get_stage(stage: Stage) -> CognitiveStage:
    return COGNITIVE_STAGES[stage.value]


def get_all_knowledge_up_to(stage: Stage) -> List[str]:
    """Retorna todo el conocimiento acumulado hasta una etapa"""
    all_knowledge = []
    for s in COGNITIVE_STAGES[:stage.value + 1]:
        all_knowledge.extend(s.knowledge)
    return all_knowledge