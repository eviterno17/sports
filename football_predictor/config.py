"""
Configuración del sistema de predicción de fútbol.

Este archivo contiene todas las configuraciones necesarias para el sistema,
incluyendo credenciales de API, rutas de archivos y parámetros del modelo.

Uso:
    1. Copiar este archivo a config_local.py
    2. Modificar API_KEY con tu clave de API-Football
    3. Ajustar parámetros según necesidad

Importante: Nunca subir config_local.py a control de versiones.
"""

import os
from pathlib import Path
from typing import Optional

# =============================================================================
# CONFIGURACIÓN DE API
# =============================================================================

# API Key de API-Football (api-sports.io)
# Registrarse gratis en: https://www.api-football.com/
# El plan gratuito incluye 100 requests/día
API_KEY: str = os.environ.get("FOOTBALL_API_KEY", "")

# Configuración de la API
API_CONFIG = {
    "base_url": "https://v3.football.api-sports.io",
    "max_retries": 3,
    "retry_delay": 2.0,
    "timeout": 30,
    "requests_per_day": 100,
    "requests_per_minute": 10,
}


# =============================================================================
# CONFIGURACIÓN DE DIRECTORIOS
# =============================================================================

# Directorio base del proyecto
BASE_DIR = Path(__file__).parent

# Directorios de datos
DATA_DIR = BASE_DIR / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
PREDICTIONS_DIR = DATA_DIR / "predictions"
CACHE_DIR = DATA_DIR / "cache"


# =============================================================================
# IDs DE EQUIPOS Y LIGAS
# =============================================================================

# IDs de ligas en API-Football v3
LEAGUE_IDS = {
    "premier_league": 39,
    "championship": 40,
    "la_liga": 140,
    "bundesliga": 78,
    "serie_a": 135,
    "ligue_1": 61,
}

# IDs de equipos para el partido de ejemplo
# Verificar IDs exactos en: https://www.api-football.com/documentation-v3#tag/Teams
TEAM_IDS = {
    "sunderland": 71,
    "burnley": 44,
    "leeds": 63,
    "sheffield_united": 62,
    "norwich": 68,
    "west_brom": 60,
}

# Temporada actual
CURRENT_SEASON = 2025


# =============================================================================
# PARÁMETROS DEL MODELO ESTADÍSTICO
# =============================================================================

MODEL_CONFIG = {
    # Promedio de goles por liga (temporada 2024-25)
    "league_avg_goals": {
        "championship": 2.65,
        "premier_league": 2.72,
        "la_liga": 2.51,
        "bundesliga": 3.10,
        "serie_a": 2.70,
        "ligue_1": 2.65,
    },

    # Factor de ventaja local (basado en Pollard, 2008)
    # 1.08 = 8% de ventaja para el equipo local
    "home_advantage": 1.08,

    # Pesos temporales para partidos recientes (Dixon & Coles, 1997)
    # El partido más reciente tiene peso 0.35, etc.
    "temporal_weights": [0.35, 0.25, 0.20, 0.12, 0.08],

    # Número de partidos a considerar
    "matches_to_analyze": 5,

    # Máximo de goles para matriz de probabilidades
    "max_goals_matrix": 7,
}


# =============================================================================
# PARÁMETROS DE TARJETAS (BOOKING POINTS)
# =============================================================================

BOOKING_CONFIG = {
    "yellow_points": 10,
    "red_points": 25,
    "second_yellow_points": 35,

    # Umbrales de fricción
    "friction_low": 40,
    "friction_normal": 55,
    "friction_high": 70,

    # Promedio de tarjetas por liga
    "league_avg_cards": {
        "championship": 4.2,
        "premier_league": 3.8,
        "la_liga": 5.2,
    },
}


# =============================================================================
# PARÁMETROS DE EFICIENCIA
# =============================================================================

EFFICIENCY_CONFIG = {
    # Benchmarks de tasa de conversión (goles/tiros al arco)
    "conversion_elite": (0.28, 0.32),
    "conversion_normal": (0.22, 0.28),
    "conversion_poor": (0.0, 0.22),
    "conversion_unsustainable": 0.35,  # Umbral de regresión

    # Benchmarks de precisión (tiros al arco/tiros totales)
    "accuracy_elite": (0.38, 0.45),
    "accuracy_normal": (0.30, 0.38),
    "accuracy_poor": (0.0, 0.30),
}


# =============================================================================
# CONFIGURACIÓN DE REPORTES
# =============================================================================

REPORT_CONFIG = {
    # Formato de tabla (grid, simple, github, latex)
    "table_format": "grid",

    # Exportar automáticamente a CSV
    "auto_export_csv": True,

    # Mostrar matriz de resultados
    "show_score_matrix": False,

    # Generar resumen en LaTeX
    "generate_latex": False,
}


# =============================================================================
# CONFIGURACIÓN DE LOGGING
# =============================================================================

LOGGING_CONFIG = {
    "level": "INFO",  # DEBUG, INFO, WARNING, ERROR
    "format": "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    "file": None,  # Ruta a archivo de log (None para solo consola)
}


# =============================================================================
# FUNCIONES DE UTILIDAD
# =============================================================================

def get_api_key() -> str:
    """
    Obtiene la API key desde variable de entorno o configuración.

    Returns:
        API key o string vacío si no está configurada
    """
    return os.environ.get("FOOTBALL_API_KEY", API_KEY)


def get_team_id(team_name: str) -> Optional[int]:
    """
    Obtiene el ID de un equipo por nombre.

    Args:
        team_name: Nombre del equipo (case insensitive)

    Returns:
        ID del equipo o None si no existe
    """
    return TEAM_IDS.get(team_name.lower().replace(" ", "_"))


def get_league_avg_goals(league: str) -> float:
    """
    Obtiene el promedio de goles de una liga.

    Args:
        league: Nombre de la liga

    Returns:
        Promedio de goles por partido
    """
    return MODEL_CONFIG["league_avg_goals"].get(league, 2.65)


def validate_config() -> bool:
    """
    Valida que la configuración sea correcta.

    Returns:
        True si la configuración es válida
    """
    errors = []

    # Verificar que los directorios existen o se pueden crear
    for dir_path in [DATA_DIR, RAW_DATA_DIR, PROCESSED_DATA_DIR, PREDICTIONS_DIR]:
        try:
            dir_path.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            errors.append(f"No se puede crear directorio {dir_path}: {e}")

    # Verificar parámetros del modelo
    if MODEL_CONFIG["home_advantage"] < 1.0 or MODEL_CONFIG["home_advantage"] > 1.5:
        errors.append("home_advantage debe estar entre 1.0 y 1.5")

    if sum(MODEL_CONFIG["temporal_weights"]) < 0.99:
        errors.append("temporal_weights debe sumar aproximadamente 1.0")

    if errors:
        for error in errors:
            print(f"Error de configuración: {error}")
        return False

    return True
