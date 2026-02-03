"""
Generador de datos sintéticos estadísticamente realistas.

Este módulo proporciona funciones para generar datos de partidos de fútbol
cuando la API no está disponible o se agotan los requests diarios.

Los parámetros están calibrados con datos reales de la EFL Championship
para mantener realismo estadístico.

Referencias:
- Distribución Poisson para goles: Maher (1982)
- Distribución Normal truncada para posesión: basado en análisis de Championship 2020-2025
"""

from typing import Dict, List, Optional
from datetime import datetime, timedelta
import numpy as np
import pandas as pd

from .utils import SYNTHETIC_PARAMS, logger


def generate_synthetic_match_data(
    n_matches: int = 5,
    team_strength: str = "medium",
    team_name: str = "TeamA",
    include_opponent_stats: bool = True,
    seed: Optional[int] = None
) -> pd.DataFrame:
    """
    Genera datos sintéticos de partidos estadísticamente realistas.

    Los datos generados siguen distribuciones calibradas con datos reales
    de la EFL Championship para mantener validez estadística en análisis.

    Args:
        n_matches: Número de partidos a generar (default: 5)
        team_strength: Nivel del equipo ("weak", "medium", "strong")
        team_name: Nombre del equipo para identificación
        include_opponent_stats: Si incluir estadísticas del oponente
        seed: Semilla para reproducibilidad (opcional)

    Returns:
        DataFrame con columnas:
        - match_id: Identificador único del partido
        - date: Fecha del partido
        - team_name: Nombre del equipo
        - is_home: Si jugó de local
        - goals_for: Goles marcados
        - goals_against: Goles recibidos
        - shots_total: Tiros totales
        - shots_on_target: Tiros al arco
        - corners: Córners a favor
        - corners_against: Córners en contra
        - yellow_cards: Tarjetas amarillas
        - red_cards: Tarjetas rojas
        - possession: Porcentaje de posesión
        - is_synthetic: Indicador de dato sintético

    Raises:
        ValueError: Si team_strength no es válido

    Example:
        >>> data = generate_synthetic_match_data(n_matches=5, team_strength="strong")
        >>> print(data.columns.tolist())
        ['match_id', 'date', 'team_name', 'is_home', 'goals_for', ...]
    """
    if seed is not None:
        np.random.seed(seed)

    if team_strength not in SYNTHETIC_PARAMS:
        raise ValueError(
            f"team_strength debe ser uno de: {list(SYNTHETIC_PARAMS.keys())}"
        )

    params = SYNTHETIC_PARAMS[team_strength]
    data: List[Dict] = []

    # Generar fechas retroactivas (partidos pasados)
    base_date = datetime.now()

    for i in range(n_matches):
        # Fecha del partido (cada ~4-7 días hacia atrás)
        days_ago = (i + 1) * np.random.randint(4, 8)
        match_date = base_date - timedelta(days=days_ago)

        # Generar estadísticas usando distribuciones apropiadas
        shots_total = _generate_truncated_normal(
            params["shots_mean"],
            params["shots_std"],
            min_val=5,
            max_val=25
        )

        shots_on_target = np.random.binomial(shots_total, params["sot_rate"])
        shots_on_target = max(1, min(shots_on_target, shots_total))

        possession = _generate_truncated_normal(
            params["possession_mean"],
            params["possession_std"],
            min_val=25,
            max_val=75
        )

        # Determinar si es local o visitante (alternar con algo de aleatoriedad)
        is_home = (i % 2 == 0) or np.random.random() > 0.5

        match = {
            "match_id": f"SYNTH_{team_name}_{i+1:03d}",
            "date": match_date.strftime("%Y-%m-%d"),
            "team_name": team_name,
            "is_home": is_home,
            "goals_for": np.random.poisson(params["goals_for_lambda"]),
            "goals_against": np.random.poisson(params["goals_against_lambda"]),
            "shots_total": shots_total,
            "shots_on_target": shots_on_target,
            "corners": np.random.poisson(params["corners_lambda"]),
            "corners_against": np.random.poisson(5.5),  # Promedio liga
            "yellow_cards": np.random.poisson(params["yellow_lambda"]),
            "red_cards": np.random.binomial(1, params["red_prob"]),
            "possession": round(possession, 1),
            "is_synthetic": True,
        }

        # Añadir estadísticas del oponente si se solicita
        if include_opponent_stats:
            opp_strength = _get_opponent_strength(team_strength)
            opp_params = SYNTHETIC_PARAMS[opp_strength]

            opp_shots = _generate_truncated_normal(
                opp_params["shots_mean"],
                opp_params["shots_std"],
                min_val=5,
                max_val=25
            )

            match["opponent_shots_total"] = opp_shots
            match["opponent_shots_on_target"] = max(
                1,
                np.random.binomial(opp_shots, opp_params["sot_rate"])
            )
            match["opponent_corners"] = match["corners_against"]
            match["opponent_possession"] = round(100 - possession, 1)

        data.append(match)

    df = pd.DataFrame(data)

    # Ordenar por fecha (más reciente primero)
    df = df.sort_values("date", ascending=False).reset_index(drop=True)

    logger.info(
        f"Generados {n_matches} partidos sintéticos para {team_name} "
        f"(fuerza: {team_strength})"
    )

    return df


def generate_head_to_head_data(
    team1_name: str,
    team2_name: str,
    n_matches: int = 5,
    team1_strength: str = "medium",
    team2_strength: str = "medium",
    seed: Optional[int] = None
) -> pd.DataFrame:
    """
    Genera historial de enfrentamientos directos sintéticos.

    Args:
        team1_name: Nombre del primer equipo
        team2_name: Nombre del segundo equipo
        n_matches: Número de enfrentamientos a generar
        team1_strength: Fuerza del equipo 1
        team2_strength: Fuerza del equipo 2
        seed: Semilla para reproducibilidad

    Returns:
        DataFrame con historial de H2H
    """
    if seed is not None:
        np.random.seed(seed)

    params1 = SYNTHETIC_PARAMS.get(team1_strength, SYNTHETIC_PARAMS["medium"])
    params2 = SYNTHETIC_PARAMS.get(team2_strength, SYNTHETIC_PARAMS["medium"])

    data: List[Dict] = []
    base_date = datetime.now()

    for i in range(n_matches):
        # Fechas más espaciadas para H2H (equipos se enfrentan ~2 veces por temporada)
        days_ago = (i + 1) * np.random.randint(60, 180)
        match_date = base_date - timedelta(days=days_ago)

        # Alternar local/visitante
        team1_is_home = i % 2 == 0

        # Ajustar lambdas por ventaja local
        if team1_is_home:
            lambda1 = params1["goals_for_lambda"] * 1.08
            lambda2 = params2["goals_for_lambda"]
        else:
            lambda1 = params1["goals_for_lambda"]
            lambda2 = params2["goals_for_lambda"] * 1.08

        goals1 = np.random.poisson(lambda1)
        goals2 = np.random.poisson(lambda2)

        match = {
            "match_id": f"H2H_{i+1:03d}",
            "date": match_date.strftime("%Y-%m-%d"),
            "home_team": team1_name if team1_is_home else team2_name,
            "away_team": team2_name if team1_is_home else team1_name,
            "home_goals": goals1 if team1_is_home else goals2,
            "away_goals": goals2 if team1_is_home else goals1,
            f"{team1_name}_goals": goals1,
            f"{team2_name}_goals": goals2,
            "is_synthetic": True,
        }

        data.append(match)

    df = pd.DataFrame(data)
    df = df.sort_values("date", ascending=False).reset_index(drop=True)

    logger.info(f"Generados {n_matches} enfrentamientos H2H sintéticos")

    return df


def _generate_truncated_normal(
    mean: float,
    std: float,
    min_val: float,
    max_val: float
) -> int:
    """
    Genera un valor de una distribución normal truncada.

    Args:
        mean: Media de la distribución
        std: Desviación estándar
        min_val: Valor mínimo permitido
        max_val: Valor máximo permitido

    Returns:
        Valor entero dentro del rango especificado
    """
    value = np.random.normal(mean, std)
    value = np.clip(value, min_val, max_val)
    return int(round(value))


def _get_opponent_strength(team_strength: str) -> str:
    """
    Determina la fuerza del oponente basándose en la fuerza del equipo.

    En promedio, equipos fuertes enfrentan mezcla de todos los niveles,
    mientras que equipos débiles también enfrentan mezcla variada.

    Args:
        team_strength: Fuerza del equipo principal

    Returns:
        Fuerza del oponente
    """
    strengths = ["weak", "medium", "strong"]
    weights = {
        "weak": [0.3, 0.5, 0.2],
        "medium": [0.33, 0.34, 0.33],
        "strong": [0.2, 0.5, 0.3],
    }
    return np.random.choice(strengths, p=weights.get(team_strength, weights["medium"]))


def validate_synthetic_data(df: pd.DataFrame) -> Dict[str, bool]:
    """
    Valida que los datos sintéticos estén dentro de rangos realistas.

    Args:
        df: DataFrame con datos sintéticos

    Returns:
        Diccionario con resultados de validación
    """
    validations = {
        "has_required_columns": all(
            col in df.columns
            for col in ["goals_for", "shots_total", "shots_on_target", "corners"]
        ),
        "goals_realistic": df["goals_for"].mean() < 5,
        "shots_realistic": 5 <= df["shots_total"].mean() <= 20,
        "possession_valid": (
            df["possession"].min() >= 20 and df["possession"].max() <= 80
        ),
        "conversion_plausible": (
            df["goals_for"].sum() <= df["shots_on_target"].sum() * 0.5
        ),
    }

    all_valid = all(validations.values())
    if not all_valid:
        failed = [k for k, v in validations.items() if not v]
        logger.warning(f"Validación fallida en: {failed}")

    return validations
