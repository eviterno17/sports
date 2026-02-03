"""
Motor de predicción estadística multivariable para fútbol.

Este módulo implementa 4 modelos estadísticos justificados académicamente:
1. Modelo de Goles (Poisson Bivariado)
2. Modelo de Córners (Regresión con ajuste contextual)
3. Modelo de Tarjetas (Booking Points)
4. Modelo de Eficiencia Ofensiva (Detección de regresión)

Referencias teóricas:
- Maher, M.J. (1982). Modelling association football scores
- Dixon, M.J. & Coles, S.G. (1997). Modelling Association Football Scores
- Pollard, R. (2008). Home Advantage in Football

Autor: Tesis de Grado
"""

from typing import Dict, List, Tuple, Optional, Any
import numpy as np
from scipy import stats
import pandas as pd

from .utils import (
    TEMPORAL_WEIGHTS,
    HOME_ADVANTAGE_FACTOR,
    BOOKING_POINTS,
    CONVERSION_BENCHMARKS,
    LEAGUE_PARAMETERS,
    calculate_weighted_average,
    logger,
)


class StatisticalEngine:
    """
    Motor de predicción con 4 modelos estadísticos justificados académicamente.

    Este motor implementa modelos probabilísticos para predecir diferentes
    aspectos de un partido de fútbol, basándose en datos históricos y
    principios estadísticos establecidos en la literatura académica.

    Attributes:
        league_avg: Promedio de goles por partido en la liga
        home_adv: Factor de ventaja local
        temporal_weights: Pesos para partidos recientes
        league_name: Nombre de la liga para parámetros específicos

    Example:
        >>> engine = StatisticalEngine(league_avg_goals=2.65)
        >>> prediction = engine.predict_match_result(home_data, away_data)
        >>> print(f"Prob. victoria local: {prediction['prob_home']}%")
    """

    def __init__(
        self,
        league_avg_goals: float = 2.65,
        home_advantage: float = HOME_ADVANTAGE_FACTOR,
        league_name: str = "championship"
    ):
        """
        Inicializa el motor de predicción.

        Args:
            league_avg_goals: Promedio de goles por partido en la liga
                             (Championship ≈ 2.65, Premier League ≈ 2.72)
            home_advantage: Factor de ventaja local (1.08 = 8% basado en Pollard, 2008)
            league_name: Nombre de la liga para obtener parámetros específicos
        """
        self.league_avg = league_avg_goals
        self.home_adv = home_advantage
        self.temporal_weights = TEMPORAL_WEIGHTS
        self.league_name = league_name

        # Obtener parámetros específicos de la liga
        self.league_params = LEAGUE_PARAMETERS.get(
            league_name,
            LEAGUE_PARAMETERS["championship"]
        )

        logger.info(
            f"StatisticalEngine inicializado para {self.league_params.name} "
            f"(avg_goals={league_avg_goals}, home_adv={home_advantage})"
        )

    def predict_match_result(
        self,
        home_data: pd.DataFrame,
        away_data: pd.DataFrame
    ) -> Dict[str, Any]:
        """
        Predice el resultado del partido usando distribución de Poisson.

        JUSTIFICACIÓN TEÓRICA:
        Los goles en fútbol siguen aproximadamente una distribución de Poisson porque:
        1. Son eventos discretos y relativamente raros
        2. Ocurren de forma independiente
        3. La probabilidad de gol en cualquier instante es constante

        FÓRMULAS:
        1. Fuerza de Ataque: AS = (Σ wi * gi) / (Σ wi) / league_avg
        2. Fuerza de Defensa: DS = (Σ wi * gai) / (Σ wi) / league_avg
        3. Lambda: λ_home = league_avg * AS_home * DS_away * home_advantage
        4. P(Home=i, Away=j) = P(X=i|λ_home) * P(Y=j|λ_away)

        Args:
            home_data: DataFrame con últimos partidos del equipo local
            away_data: DataFrame con últimos partidos del equipo visitante

        Returns:
            Dict con:
            - lambda_home, lambda_away: Goles esperados
            - prob_home, prob_draw, prob_away: Probabilidades 1X2
            - prob_over_25: P(Total > 2.5)
            - prob_btts: P(ambos equipos marcan)
            - most_likely_score: Resultado más probable
            - score_matrix: Matriz de probabilidades (6x6)
        """
        # Calcular fuerzas de ataque y defensa ponderadas
        home_attack = self._calculate_strength(home_data, "goals_for", "attack")
        home_defense = self._calculate_strength(home_data, "goals_against", "defense")
        away_attack = self._calculate_strength(away_data, "goals_for", "attack")
        away_defense = self._calculate_strength(away_data, "goals_against", "defense")

        # Calcular lambdas (goles esperados)
        # λ_home = liga_avg × ataque_local × defensa_visitante × ventaja_local
        lambda_home = (
            self.league_avg *
            home_attack *
            away_defense *
            self.home_adv
        )

        # λ_away = liga_avg × ataque_visitante × defensa_local
        lambda_away = (
            self.league_avg *
            away_attack *
            home_defense
        )

        # Limitar lambdas a valores razonables
        lambda_home = np.clip(lambda_home, 0.5, 4.0)
        lambda_away = np.clip(lambda_away, 0.3, 3.5)

        # Construir matriz de probabilidades (hasta 6-6 para capturar >99.5%)
        max_goals = 7
        prob_matrix = np.zeros((max_goals, max_goals))

        for i in range(max_goals):
            for j in range(max_goals):
                prob_matrix[i, j] = (
                    stats.poisson.pmf(i, lambda_home) *
                    stats.poisson.pmf(j, lambda_away)
                )

        # Calcular probabilidades 1X2
        prob_home = np.sum(np.tril(prob_matrix, -1))  # i > j (victoria local)
        prob_draw = np.sum(np.diag(prob_matrix))       # i = j (empate)
        prob_away = np.sum(np.triu(prob_matrix, 1))    # i < j (victoria visitante)

        # Normalizar para que sumen 100%
        total_prob = prob_home + prob_draw + prob_away
        prob_home = prob_home / total_prob
        prob_draw = prob_draw / total_prob
        prob_away = prob_away / total_prob

        # Over 2.5 goles
        prob_over_25 = sum(
            prob_matrix[i, j]
            for i in range(max_goals)
            for j in range(max_goals)
            if i + j > 2
        )

        # BTTS (Both Teams To Score)
        prob_btts = sum(
            prob_matrix[i, j]
            for i in range(1, max_goals)
            for j in range(1, max_goals)
        )

        # Encontrar resultado más probable
        most_likely = self._get_most_likely_score(prob_matrix)

        return {
            "lambda_home": round(lambda_home, 2),
            "lambda_away": round(lambda_away, 2),
            "prob_home": round(prob_home * 100, 1),
            "prob_draw": round(prob_draw * 100, 1),
            "prob_away": round(prob_away * 100, 1),
            "prob_over_25": round(prob_over_25 * 100, 1),
            "prob_under_25": round((1 - prob_over_25) * 100, 1),
            "prob_btts": round(prob_btts * 100, 1),
            "prob_btts_no": round((1 - prob_btts) * 100, 1),
            "most_likely_score": most_likely,
            "score_matrix": prob_matrix.tolist(),
            "home_attack_strength": round(home_attack, 3),
            "home_defense_strength": round(home_defense, 3),
            "away_attack_strength": round(away_attack, 3),
            "away_defense_strength": round(away_defense, 3),
        }

    def predict_corners(
        self,
        home_data: pd.DataFrame,
        away_data: pd.DataFrame,
        home_is_favorite: bool = False
    ) -> Dict[str, Any]:
        """
        Predice el total de córners del partido.

        JUSTIFICACIÓN:
        Los córners correlacionan con:
        - Dominio territorial (r ≈ 0.45 con posesión)
        - Presión ofensiva (r ≈ 0.52 con tiros totales)
        - Calidad del equipo

        FÓRMULA BASE:
        E[Corners_total] = (CK_home_avg + CK_away_conceded_avg +
                           CK_away_avg + CK_home_conceded_avg) / 2

        AJUSTES CONTEXTUALES:
        1. Si equipo es favorito: +1.5 córners (mayor territorio)
        2. Si posesión > 55%: multiplicar por 1.12
        3. Regresión a la media: 0.85 * predicción + 0.15 * liga_avg

        Args:
            home_data: DataFrame con datos del equipo local
            away_data: DataFrame con datos del equipo visitante
            home_is_favorite: Si el local es favorito (cuota < 1.80)

        Returns:
            Dict con predicciones de córners
        """
        LEAGUE_CORNERS_AVG = self.league_params.avg_corners_per_match

        # Promedios ponderados de córners
        home_corners_for = self._calculate_weighted_stat(
            home_data["corners"].tolist()
        )
        home_corners_against = self._calculate_weighted_stat(
            home_data.get("corners_against", home_data["corners"]).tolist()
        )
        away_corners_for = self._calculate_weighted_stat(
            away_data["corners"].tolist()
        )
        away_corners_against = self._calculate_weighted_stat(
            away_data.get("corners_against", away_data["corners"]).tolist()
        )

        # Predicción base por equipo
        home_expected = (home_corners_for + away_corners_against) / 2
        away_expected = (away_corners_for + home_corners_against) / 2

        # Ajuste por favorito (mayor dominio territorial)
        if home_is_favorite:
            home_expected += 1.5
            away_expected -= 0.5

        # Ajuste por posesión alta
        if "possession" in home_data.columns:
            home_possession = home_data["possession"].mean()
            if home_possession > 55:
                possession_factor = 1 + (home_possession - 50) / 100
                home_expected *= possession_factor
            elif home_possession < 45:
                possession_factor = 1 - (50 - home_possession) / 100
                home_expected *= possession_factor
                away_expected *= (2 - possession_factor)

        total_expected = home_expected + away_expected

        # Regresión a la media (evitar predicciones extremas)
        total_expected = 0.85 * total_expected + 0.15 * LEAGUE_CORNERS_AVG

        # Calcular confianza basada en varianza
        confidence = self._calculate_corners_confidence(home_data, away_data)

        # Sugerir línea
        line = int(total_expected) - 0.5
        if total_expected % 1 > 0.5:
            line = int(total_expected) + 0.5

        return {
            "home_corners": round(home_expected, 1),
            "away_corners": round(away_expected, 1),
            "total_corners": round(total_expected, 1),
            "line_suggestion": f"Over {line}",
            "prob_over_line": round(self._prob_over_corners(total_expected, line), 1),
            "confidence": confidence,
            "league_average": LEAGUE_CORNERS_AVG,
        }

    def predict_booking_points(
        self,
        home_data: pd.DataFrame,
        away_data: pd.DataFrame,
        referee_factor: float = 1.0
    ) -> Dict[str, Any]:
        """
        Predice puntos de tarjetas (Booking Points).

        SISTEMA DE PUNTUACIÓN (estándar casas de apuestas):
        - Tarjeta Amarilla = 10 puntos
        - Tarjeta Roja = 25 puntos
        - Segunda Amarilla (→ Roja) = 35 puntos

        FÓRMULA:
        BP_equipo = 10 * Avg_Yellow + 25 * Avg_Red

        FACTOR ÁRBITRO:
        - Factor = tarjetas_árbitro / promedio_liga
        - BP_ajustado = BP_base * factor_árbitro

        CLASIFICACIÓN:
        - BP < 40: Low friction (partido limpio)
        - 40 ≤ BP < 55: Normal
        - BP ≥ 55: High friction (partido caliente)

        Args:
            home_data: DataFrame del equipo local
            away_data: DataFrame del equipo visitante
            referee_factor: Factor del árbitro (1.0 = promedio)

        Returns:
            Dict con predicciones de tarjetas
        """
        YELLOW_POINTS = BOOKING_POINTS["yellow"]
        RED_POINTS = BOOKING_POINTS["red"]
        LEAGUE_AVG_CARDS = self.league_params.avg_cards_per_match

        # Calcular BP promedio de cada equipo
        home_yellows = self._calculate_weighted_stat(
            home_data["yellow_cards"].tolist()
        )
        home_reds = self._calculate_weighted_stat(
            home_data["red_cards"].tolist()
        )

        away_yellows = self._calculate_weighted_stat(
            away_data["yellow_cards"].tolist()
        )
        away_reds = self._calculate_weighted_stat(
            away_data["red_cards"].tolist()
        )

        # Booking Points por equipo
        home_bp = home_yellows * YELLOW_POINTS + home_reds * RED_POINTS
        away_bp = away_yellows * YELLOW_POINTS + away_reds * RED_POINTS

        total_bp_base = home_bp + away_bp

        # Ajuste por árbitro
        total_bp_adjusted = total_bp_base * referee_factor

        # Clasificación del partido
        if total_bp_adjusted < 40:
            friction_level = "Low friction - Partido limpio esperado"
            recommendation = "Considerar Under en mercado de tarjetas"
        elif total_bp_adjusted < 55:
            friction_level = "Normal - Intensidad media"
            recommendation = "Sin edge claro en mercado de tarjetas"
        else:
            friction_level = "High friction - Partido caliente"
            recommendation = "Valor en Over tarjetas"

        # Estimar tarjetas individuales
        expected_yellows = (total_bp_adjusted - RED_POINTS * 0.1) / YELLOW_POINTS
        expected_reds = 0.1  # Promedio Championship

        return {
            "home_booking_points": round(home_bp, 1),
            "away_booking_points": round(away_bp, 1),
            "total_booking_points": round(total_bp_adjusted, 1),
            "friction_level": friction_level,
            "recommendation": recommendation,
            "expected_yellows": round(expected_yellows, 1),
            "expected_reds": round(expected_reds, 2),
            "home_avg_yellows": round(home_yellows, 2),
            "away_avg_yellows": round(away_yellows, 2),
            "referee_factor": referee_factor,
            "league_avg_cards": LEAGUE_AVG_CARDS,
        }

    def analyze_conversion_efficiency(
        self,
        team_data: pd.DataFrame
    ) -> Dict[str, Any]:
        """
        Analiza eficiencia de conversión para detectar regresión estadística.

        MÉTRICAS:
        1. Conversion Rate = Goals / Shots_on_Target
        2. Shot Accuracy = Shots_on_Target / Total_Shots
        3. xG_aproximado = SoT * 0.32 + Shots_insidebox * 0.12

        BENCHMARKS (Championship 2020-2025):
        - Elite: 0.28-0.32
        - Normal: 0.22-0.28
        - Pobre: < 0.22
        - INSOSTENIBLE: > 0.35 → Regresión esperada

        Args:
            team_data: DataFrame con datos del equipo

        Returns:
            Dict con análisis de eficiencia y alertas
        """
        total_goals = team_data["goals_for"].sum()
        total_sot = team_data["shots_on_target"].sum()
        total_shots = team_data["shots_total"].sum()

        # Evitar división por cero
        conversion_rate = total_goals / max(total_sot, 1)
        shot_accuracy = total_sot / max(total_shots, 1)

        # xG aproximado (sin datos reales de xG)
        xg_approx = total_sot * 0.32

        # Sobre/bajo rendimiento
        goal_difference = total_goals - xg_approx

        # Clasificación y advertencias
        warnings: List[str] = []
        regression_signal = "stable"

        if conversion_rate > CONVERSION_BENCHMARKS["unsustainable"][0]:
            warnings.append(
                "⚠️ REGRESIÓN ESPERADA: Tasa de conversión insostenible (>35%). "
                "Rendimiento probablemente inflado por suerte."
            )
            regression_signal = "negative"
        elif conversion_rate < CONVERSION_BENCHMARKS["poor"][1] * 0.8:
            warnings.append(
                "📈 REGRESIÓN POSITIVA POSIBLE: Eficiencia muy baja (<18%). "
                "Equipo podría mejorar resultados manteniendo mismo juego."
            )
            regression_signal = "positive"

        # Nivel de eficiencia
        if conversion_rate >= CONVERSION_BENCHMARKS["elite"][0]:
            efficiency_level = "Elite"
        elif conversion_rate >= CONVERSION_BENCHMARKS["normal"][0]:
            efficiency_level = "Normal"
        else:
            efficiency_level = "Pobre"

        # Análisis de precisión
        if shot_accuracy > 0.40:
            accuracy_level = "Elite"
        elif shot_accuracy > 0.30:
            accuracy_level = "Normal"
        else:
            accuracy_level = "Pobre"
            warnings.append(
                "📉 Baja precisión de tiros. Posible problema de calidad de ocasiones."
            )

        return {
            "conversion_rate": round(conversion_rate * 100, 1),
            "shot_accuracy": round(shot_accuracy * 100, 1),
            "efficiency_level": efficiency_level,
            "accuracy_level": accuracy_level,
            "regression_signal": regression_signal,
            "xg_approximate": round(xg_approx, 2),
            "goal_overperformance": round(goal_difference, 2),
            "warnings": warnings,
            "total_goals": int(total_goals),
            "total_shots_on_target": int(total_sot),
            "total_shots": int(total_shots),
            "games_analyzed": len(team_data),
        }

    def get_combined_prediction(
        self,
        home_data: pd.DataFrame,
        away_data: pd.DataFrame,
        home_is_favorite: bool = False,
        referee_factor: float = 1.0
    ) -> Dict[str, Any]:
        """
        Genera predicción combinada con todos los modelos.

        Args:
            home_data: Datos del equipo local
            away_data: Datos del equipo visitante
            home_is_favorite: Si el local es favorito
            referee_factor: Factor del árbitro

        Returns:
            Dict con todas las predicciones consolidadas
        """
        # Ejecutar todos los modelos
        match_pred = self.predict_match_result(home_data, away_data)
        corners_pred = self.predict_corners(
            home_data, away_data, home_is_favorite
        )
        cards_pred = self.predict_booking_points(
            home_data, away_data, referee_factor
        )
        home_efficiency = self.analyze_conversion_efficiency(home_data)
        away_efficiency = self.analyze_conversion_efficiency(away_data)

        # Combinar advertencias
        all_warnings = (
            home_efficiency.get("warnings", []) +
            away_efficiency.get("warnings", [])
        )

        return {
            **match_pred,
            "total_corners": corners_pred["total_corners"],
            "corners_line": corners_pred["line_suggestion"],
            "corners_confidence": corners_pred["confidence"],
            "total_booking_points": cards_pred["total_booking_points"],
            "friction_level": cards_pred["friction_level"],
            "home_efficiency": home_efficiency,
            "away_efficiency": away_efficiency,
            "warnings": all_warnings,
        }

    # =========================================================================
    # Métodos auxiliares privados
    # =========================================================================

    def _calculate_strength(
        self,
        data: pd.DataFrame,
        column: str,
        strength_type: str
    ) -> float:
        """
        Calcula fuerza de ataque o defensa normalizada.

        Args:
            data: DataFrame con datos del equipo
            column: Columna a usar (goals_for o goals_against)
            strength_type: "attack" o "defense"

        Returns:
            Fuerza normalizada respecto a la media de la liga
        """
        if column not in data.columns:
            return 1.0

        values = data[column].tolist()
        weighted_avg = self._calculate_weighted_stat(values)

        # Normalizar respecto a la media de la liga
        strength = weighted_avg / (self.league_avg / 2)

        # Limitar a valores razonables
        return np.clip(strength, 0.5, 2.0)

    def _calculate_weighted_stat(self, values: List[float]) -> float:
        """
        Calcula estadística ponderada temporalmente.

        Args:
            values: Lista de valores (más reciente primero)

        Returns:
            Promedio ponderado
        """
        if not values:
            return 0.0

        weights = self.temporal_weights[:len(values)]
        weight_sum = sum(weights)
        normalized_weights = [w / weight_sum for w in weights]

        return sum(v * w for v, w in zip(values, normalized_weights))

    def _get_most_likely_score(self, prob_matrix: np.ndarray) -> str:
        """Encuentra el resultado más probable de la matriz."""
        max_idx = np.unravel_index(np.argmax(prob_matrix), prob_matrix.shape)
        max_prob = prob_matrix[max_idx] * 100
        return f"{max_idx[0]}-{max_idx[1]} ({max_prob:.1f}%)"

    def _calculate_corners_confidence(
        self,
        home_data: pd.DataFrame,
        away_data: pd.DataFrame
    ) -> str:
        """Calcula nivel de confianza para predicción de córners."""
        if "corners" not in home_data.columns:
            return "Baja"

        home_std = home_data["corners"].std()
        away_std = away_data["corners"].std()
        avg_std = (home_std + away_std) / 2

        if avg_std < 1.5:
            return "Alta"
        elif avg_std < 2.5:
            return "Media"
        else:
            return "Baja"

    def _prob_over_corners(self, expected: float, line: float) -> float:
        """
        Calcula probabilidad de Over en córners usando Poisson.

        Args:
            expected: Córners esperados
            line: Línea a evaluar

        Returns:
            Probabilidad de Over (%)
        """
        # Usar Poisson para aproximar
        prob_under = stats.poisson.cdf(int(line), expected)
        return (1 - prob_under) * 100
