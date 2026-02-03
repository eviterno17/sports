"""
Utilidades y constantes para el sistema de predicción de fútbol.

Este módulo contiene:
- Constantes de ligas y equipos
- Parámetros estadísticos de referencia
- Funciones auxiliares comunes
"""

from typing import Dict, List, Any
from dataclasses import dataclass
import logging

# Configuración de logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


# =============================================================================
# CONSTANTES DE LIGAS (API-Football v3)
# =============================================================================

LEAGUE_IDS: Dict[str, int] = {
    "premier_league": 39,
    "championship": 40,      # EFL Championship - Segunda División Inglaterra
    "la_liga": 140,
    "bundesliga": 78,
    "serie_a": 135,
    "ligue_1": 61,
    "league_one": 41,        # Tercera división Inglaterra
    "league_two": 42,        # Cuarta división Inglaterra
}

# IDs de equipos para el partido de ejemplo
TEAM_IDS: Dict[str, int] = {
    "sunderland": 71,
    "burnley": 44,
    "leeds": 63,
    "sheffield_united": 62,
    "norwich": 68,
    "west_brom": 60,
    "middlesbrough": 69,
    "coventry": 1077,
    "watford": 38,
    "bristol_city": 50,
}


# =============================================================================
# PARÁMETROS ESTADÍSTICOS POR LIGA
# =============================================================================

@dataclass(frozen=True)
class LeagueParameters:
    """Parámetros estadísticos de referencia para una liga."""
    name: str
    avg_goals_per_match: float
    avg_corners_per_match: float
    avg_cards_per_match: float
    home_win_rate: float
    draw_rate: float
    away_win_rate: float


LEAGUE_PARAMETERS: Dict[str, LeagueParameters] = {
    "championship": LeagueParameters(
        name="EFL Championship",
        avg_goals_per_match=2.65,
        avg_corners_per_match=10.5,
        avg_cards_per_match=4.2,
        home_win_rate=0.42,
        draw_rate=0.26,
        away_win_rate=0.32,
    ),
    "premier_league": LeagueParameters(
        name="Premier League",
        avg_goals_per_match=2.72,
        avg_corners_per_match=10.8,
        avg_cards_per_match=3.8,
        home_win_rate=0.45,
        draw_rate=0.24,
        away_win_rate=0.31,
    ),
    "la_liga": LeagueParameters(
        name="La Liga",
        avg_goals_per_match=2.51,
        avg_corners_per_match=9.8,
        avg_cards_per_match=5.2,
        home_win_rate=0.47,
        draw_rate=0.25,
        away_win_rate=0.28,
    ),
}


# =============================================================================
# PARÁMETROS PARA DATOS SINTÉTICOS
# =============================================================================

SYNTHETIC_PARAMS: Dict[str, Dict[str, Any]] = {
    "weak": {
        "goals_for_lambda": 0.9,
        "goals_against_lambda": 1.6,
        "shots_mean": 10,
        "shots_std": 3,
        "sot_rate": 0.30,
        "corners_lambda": 4.2,
        "yellow_lambda": 1.5,
        "red_prob": 0.03,
        "possession_mean": 42,
        "possession_std": 5,
    },
    "medium": {
        "goals_for_lambda": 1.3,
        "goals_against_lambda": 1.2,
        "shots_mean": 13,
        "shots_std": 3,
        "sot_rate": 0.35,
        "corners_lambda": 5.5,
        "yellow_lambda": 1.8,
        "red_prob": 0.05,
        "possession_mean": 50,
        "possession_std": 5,
    },
    "strong": {
        "goals_for_lambda": 1.7,
        "goals_against_lambda": 0.9,
        "shots_mean": 16,
        "shots_std": 3,
        "sot_rate": 0.40,
        "corners_lambda": 6.8,
        "yellow_lambda": 2.0,
        "red_prob": 0.07,
        "possession_mean": 58,
        "possession_std": 5,
    },
}


# =============================================================================
# PESOS TEMPORALES (Dixon & Coles, 1997)
# =============================================================================

# Pesos para partidos más recientes (suma = 1.0)
TEMPORAL_WEIGHTS: List[float] = [0.35, 0.25, 0.20, 0.12, 0.08]

# Pesos extendidos para 10 partidos
TEMPORAL_WEIGHTS_EXTENDED: List[float] = [
    0.20, 0.16, 0.14, 0.12, 0.10, 0.08, 0.07, 0.06, 0.04, 0.03
]


# =============================================================================
# CONSTANTES DE TARJETAS (Booking Points)
# =============================================================================

BOOKING_POINTS: Dict[str, int] = {
    "yellow": 10,
    "red": 25,
    "second_yellow": 35,  # 10 + 25
}

FRICTION_THRESHOLDS: Dict[str, int] = {
    "low": 40,
    "normal": 55,
    "high": 70,
}


# =============================================================================
# BENCHMARKS DE EFICIENCIA
# =============================================================================

CONVERSION_BENCHMARKS: Dict[str, tuple] = {
    "elite": (0.28, 0.32),
    "normal": (0.22, 0.28),
    "poor": (0.0, 0.22),
    "unsustainable": (0.35, 1.0),  # Regresión esperada
}

SHOT_ACCURACY_BENCHMARKS: Dict[str, tuple] = {
    "elite": (0.38, 0.45),
    "normal": (0.30, 0.38),
    "poor": (0.0, 0.30),
}


# =============================================================================
# FACTOR DE VENTAJA LOCAL
# =============================================================================

# Basado en Pollard (2008) - aproximadamente 8% de ventaja
HOME_ADVANTAGE_FACTOR: float = 1.08


# =============================================================================
# FUNCIONES AUXILIARES
# =============================================================================

def calculate_weighted_average(values: List[float], weights: List[float] = None) -> float:
    """
    Calcula el promedio ponderado de una lista de valores.

    Args:
        values: Lista de valores numéricos
        weights: Lista de pesos (opcional, usa TEMPORAL_WEIGHTS por defecto)

    Returns:
        Promedio ponderado

    Raises:
        ValueError: Si las listas están vacías o tienen longitudes incompatibles
    """
    if not values:
        raise ValueError("La lista de valores no puede estar vacía")

    if weights is None:
        # Usar pesos temporales según la cantidad de valores
        if len(values) <= 5:
            weights = TEMPORAL_WEIGHTS[:len(values)]
        else:
            weights = TEMPORAL_WEIGHTS_EXTENDED[:len(values)]

    # Normalizar pesos si no suman 1
    weights = weights[:len(values)]
    weight_sum = sum(weights)
    normalized_weights = [w / weight_sum for w in weights]

    return sum(v * w for v, w in zip(values, normalized_weights))


def normalize_probabilities(probs: Dict[str, float]) -> Dict[str, float]:
    """
    Normaliza probabilidades para que sumen 100%.

    Args:
        probs: Diccionario con probabilidades

    Returns:
        Diccionario con probabilidades normalizadas
    """
    total = sum(probs.values())
    if total == 0:
        return probs
    return {k: (v / total) * 100 for k, v in probs.items()}


def parse_percentage(value: Any) -> float:
    """
    Parsea un valor de porcentaje (string o número) a float.

    Args:
        value: Valor a parsear (ej: "58%" o 58)

    Returns:
        Valor float (ej: 58.0)
    """
    if value is None:
        return 0.0
    if isinstance(value, str):
        return float(value.replace('%', '').strip())
    return float(value)


def get_stat_value(statistics: List[Dict], stat_type: str) -> Any:
    """
    Extrae un valor específico de la lista de estadísticas de API-Football.

    Args:
        statistics: Lista de diccionarios con estadísticas
        stat_type: Tipo de estadística a buscar

    Returns:
        Valor de la estadística o None si no existe
    """
    for stat in statistics:
        if stat.get('type') == stat_type:
            return stat.get('value')
    return None
