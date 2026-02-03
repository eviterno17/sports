"""
Tests unitarios para el sistema de predicción de fútbol.

Este módulo contiene tests para verificar el correcto funcionamiento de:
1. Generación de datos sintéticos
2. Modelos estadísticos
3. Sistema de almacenamiento
4. Generación de reportes

Ejecutar con: pytest tests/test_models.py -v
"""

import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

# Añadir el directorio padre al path para imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.synthetic_data import (
    generate_synthetic_match_data,
    generate_head_to_head_data,
    validate_synthetic_data,
)
from src.statistical_models import StatisticalEngine
from src.storage import DataStorage
from src.utils import (
    calculate_weighted_average,
    normalize_probabilities,
    parse_percentage,
    TEMPORAL_WEIGHTS,
)


# =============================================================================
# FIXTURES
# =============================================================================

@pytest.fixture
def sample_home_data():
    """Genera datos de ejemplo para equipo local."""
    return generate_synthetic_match_data(
        n_matches=5,
        team_strength="medium",
        team_name="TeamHome",
        seed=42,
    )


@pytest.fixture
def sample_away_data():
    """Genera datos de ejemplo para equipo visitante."""
    return generate_synthetic_match_data(
        n_matches=5,
        team_strength="strong",
        team_name="TeamAway",
        seed=123,
    )


@pytest.fixture
def statistical_engine():
    """Crea instancia del motor estadístico."""
    return StatisticalEngine(
        league_avg_goals=2.65,
        home_advantage=1.08,
        league_name="championship",
    )


@pytest.fixture
def temp_storage():
    """Crea almacenamiento temporal para tests."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield DataStorage(base_dir=tmpdir)


# =============================================================================
# TEST: DATOS SINTÉTICOS
# =============================================================================

class TestSyntheticData:
    """Tests para generación de datos sintéticos."""

    def test_generate_synthetic_data_returns_dataframe(self):
        """Verifica que generate_synthetic_match_data retorna un DataFrame."""
        data = generate_synthetic_match_data(n_matches=5)
        assert isinstance(data, pd.DataFrame)
        assert len(data) == 5

    def test_synthetic_data_has_required_columns(self):
        """Verifica que los datos sintéticos tienen las columnas requeridas."""
        data = generate_synthetic_match_data(n_matches=3)

        required_columns = [
            "match_id",
            "goals_for",
            "goals_against",
            "shots_total",
            "shots_on_target",
            "corners",
            "yellow_cards",
            "red_cards",
            "possession",
            "is_synthetic",
        ]

        for col in required_columns:
            assert col in data.columns, f"Columna faltante: {col}"

    def test_synthetic_data_values_are_realistic(self):
        """Verifica que los valores generados están en rangos realistas."""
        data = generate_synthetic_match_data(n_matches=10, seed=42)

        # Goles: 0-6 es razonable
        assert data["goals_for"].min() >= 0
        assert data["goals_for"].max() <= 8

        # Tiros: 5-25 es razonable
        assert data["shots_total"].min() >= 5
        assert data["shots_total"].max() <= 25

        # Posesión: 25-75% es razonable
        assert data["possession"].min() >= 20
        assert data["possession"].max() <= 80

    def test_different_team_strengths(self):
        """Verifica que diferentes fuerzas generan diferentes promedios."""
        weak = generate_synthetic_match_data(
            n_matches=100, team_strength="weak", seed=42
        )
        strong = generate_synthetic_match_data(
            n_matches=100, team_strength="strong", seed=42
        )

        # Equipos fuertes deberían tener más goles a favor en promedio
        assert strong["goals_for"].mean() > weak["goals_for"].mean()

        # Equipos débiles deberían recibir más goles
        assert weak["goals_against"].mean() > strong["goals_against"].mean()

    def test_reproducibility_with_seed(self):
        """Verifica que la semilla produce resultados reproducibles."""
        data1 = generate_synthetic_match_data(n_matches=5, seed=42)
        data2 = generate_synthetic_match_data(n_matches=5, seed=42)

        pd.testing.assert_frame_equal(data1, data2)

    def test_invalid_team_strength_raises_error(self):
        """Verifica que fuerza de equipo inválida lanza error."""
        with pytest.raises(ValueError):
            generate_synthetic_match_data(team_strength="invalid")

    def test_validate_synthetic_data(self):
        """Verifica la función de validación de datos sintéticos."""
        data = generate_synthetic_match_data(n_matches=5, seed=42)
        validations = validate_synthetic_data(data)

        assert validations["has_required_columns"]
        assert validations["goals_realistic"]
        assert validations["shots_realistic"]
        assert validations["possession_valid"]


# =============================================================================
# TEST: MODELOS ESTADÍSTICOS
# =============================================================================

class TestStatisticalEngine:
    """Tests para el motor de predicción estadística."""

    def test_predict_match_result_probabilities_sum_to_100(
        self,
        statistical_engine,
        sample_home_data,
        sample_away_data,
    ):
        """Verifica que las probabilidades 1X2 suman aproximadamente 100%."""
        result = statistical_engine.predict_match_result(
            sample_home_data,
            sample_away_data,
        )

        total = (
            result["prob_home"] +
            result["prob_draw"] +
            result["prob_away"]
        )

        # Permitir pequeño error de redondeo
        assert 99.5 <= total <= 100.5, f"Total: {total}"

    def test_predict_match_result_has_required_keys(
        self,
        statistical_engine,
        sample_home_data,
        sample_away_data,
    ):
        """Verifica que la predicción tiene todas las claves requeridas."""
        result = statistical_engine.predict_match_result(
            sample_home_data,
            sample_away_data,
        )

        required_keys = [
            "lambda_home",
            "lambda_away",
            "prob_home",
            "prob_draw",
            "prob_away",
            "prob_over_25",
            "prob_btts",
            "most_likely_score",
        ]

        for key in required_keys:
            assert key in result, f"Clave faltante: {key}"

    def test_lambda_values_are_positive(
        self,
        statistical_engine,
        sample_home_data,
        sample_away_data,
    ):
        """Verifica que los valores lambda son positivos."""
        result = statistical_engine.predict_match_result(
            sample_home_data,
            sample_away_data,
        )

        assert result["lambda_home"] > 0
        assert result["lambda_away"] > 0

    def test_home_advantage_increases_home_lambda(self):
        """Verifica que la ventaja local aumenta el lambda del local."""
        engine_no_adv = StatisticalEngine(
            league_avg_goals=2.65,
            home_advantage=1.0,
        )
        engine_with_adv = StatisticalEngine(
            league_avg_goals=2.65,
            home_advantage=1.15,
        )

        data = generate_synthetic_match_data(n_matches=5, seed=42)

        result_no_adv = engine_no_adv.predict_match_result(data, data)
        result_with_adv = engine_with_adv.predict_match_result(data, data)

        assert result_with_adv["lambda_home"] > result_no_adv["lambda_home"]

    def test_predict_corners_returns_positive_values(
        self,
        statistical_engine,
        sample_home_data,
        sample_away_data,
    ):
        """Verifica que la predicción de córners es positiva."""
        result = statistical_engine.predict_corners(
            sample_home_data,
            sample_away_data,
        )

        assert result["total_corners"] > 0
        assert result["home_corners"] >= 0
        assert result["away_corners"] >= 0

    def test_predict_booking_points_classification(
        self,
        statistical_engine,
        sample_home_data,
        sample_away_data,
    ):
        """Verifica la clasificación de fricción del partido."""
        result = statistical_engine.predict_booking_points(
            sample_home_data,
            sample_away_data,
        )

        assert "friction_level" in result
        assert "total_booking_points" in result
        assert result["total_booking_points"] >= 0

    def test_analyze_conversion_efficiency(
        self,
        statistical_engine,
        sample_home_data,
    ):
        """Verifica el análisis de eficiencia de conversión."""
        result = statistical_engine.analyze_conversion_efficiency(sample_home_data)

        assert "conversion_rate" in result
        assert "efficiency_level" in result
        assert "regression_signal" in result

        # Conversion rate debe estar entre 0 y 100
        assert 0 <= result["conversion_rate"] <= 100

        # Regression signal debe ser uno de los valores esperados
        assert result["regression_signal"] in ["stable", "positive", "negative"]


# =============================================================================
# TEST: ALMACENAMIENTO
# =============================================================================

class TestDataStorage:
    """Tests para el sistema de almacenamiento."""

    def test_save_and_load_team_matches(self, temp_storage, sample_home_data):
        """Verifica guardar y cargar partidos de un equipo."""
        temp_storage.save_team_matches("TestTeam", sample_home_data, 2025)
        loaded = temp_storage.load_team_matches("TestTeam", 2025)

        assert loaded is not None
        assert len(loaded) == len(sample_home_data)

    def test_save_prediction(self, temp_storage):
        """Verifica guardar una predicción."""
        predictions = {
            "prob_home": 45.5,
            "prob_draw": 28.0,
            "prob_away": 26.5,
            "lambda_home": 1.45,
            "lambda_away": 1.15,
        }

        path = temp_storage.save_prediction(
            "TeamA",
            "TeamB",
            "2026-02-02",
            predictions,
        )

        assert os.path.exists(path)

    def test_load_nonexistent_team_returns_none(self, temp_storage):
        """Verifica que cargar equipo inexistente retorna None."""
        result = temp_storage.load_team_matches("NonExistent", 2025)
        assert result is None

    def test_storage_stats(self, temp_storage, sample_home_data):
        """Verifica estadísticas de almacenamiento."""
        temp_storage.save_team_matches("TestTeam", sample_home_data, 2025)
        stats = temp_storage.get_storage_stats()

        assert stats["raw_files"] == 1
        assert stats["total_size_mb"] >= 0


# =============================================================================
# TEST: UTILIDADES
# =============================================================================

class TestUtils:
    """Tests para funciones de utilidad."""

    def test_calculate_weighted_average(self):
        """Verifica cálculo de promedio ponderado."""
        values = [5, 4, 3, 2, 1]
        result = calculate_weighted_average(values, TEMPORAL_WEIGHTS)

        # Con pesos [0.35, 0.25, 0.20, 0.12, 0.08]:
        # 5*0.35 + 4*0.25 + 3*0.20 + 2*0.12 + 1*0.08 = 1.75 + 1.0 + 0.6 + 0.24 + 0.08 = 3.67
        expected = 5 * 0.35 + 4 * 0.25 + 3 * 0.20 + 2 * 0.12 + 1 * 0.08
        assert abs(result - expected) < 0.01

    def test_weighted_average_empty_list_raises_error(self):
        """Verifica que lista vacía lanza error."""
        with pytest.raises(ValueError):
            calculate_weighted_average([])

    def test_normalize_probabilities(self):
        """Verifica normalización de probabilidades."""
        probs = {"a": 30, "b": 40, "c": 30}
        normalized = normalize_probabilities(probs)

        assert abs(sum(normalized.values()) - 100) < 0.01

    def test_parse_percentage_string(self):
        """Verifica parseo de porcentaje desde string."""
        assert parse_percentage("58%") == 58.0
        assert parse_percentage("42.5%") == 42.5

    def test_parse_percentage_number(self):
        """Verifica parseo de porcentaje desde número."""
        assert parse_percentage(58) == 58.0
        assert parse_percentage(42.5) == 42.5

    def test_parse_percentage_none(self):
        """Verifica parseo de None."""
        assert parse_percentage(None) == 0.0


# =============================================================================
# TEST: INTEGRACIÓN
# =============================================================================

class TestIntegration:
    """Tests de integración del sistema completo."""

    def test_full_prediction_workflow(
        self,
        temp_storage,
        statistical_engine,
        sample_home_data,
        sample_away_data,
    ):
        """Verifica el flujo completo de predicción."""
        # 1. Guardar datos
        temp_storage.save_team_matches("Home", sample_home_data, 2025)
        temp_storage.save_team_matches("Away", sample_away_data, 2025)

        # 2. Generar predicciones
        match_pred = statistical_engine.predict_match_result(
            sample_home_data,
            sample_away_data,
        )
        corners_pred = statistical_engine.predict_corners(
            sample_home_data,
            sample_away_data,
        )
        cards_pred = statistical_engine.predict_booking_points(
            sample_home_data,
            sample_away_data,
        )

        # 3. Combinar predicciones
        all_predictions = {
            **match_pred,
            "total_corners": corners_pred["total_corners"],
            "total_booking_points": cards_pred["total_booking_points"],
        }

        # 4. Guardar predicción
        path = temp_storage.save_prediction(
            "Home",
            "Away",
            "2026-02-02",
            all_predictions,
        )

        # 5. Verificar resultado
        assert os.path.exists(path)
        assert 99.5 <= (
            all_predictions["prob_home"] +
            all_predictions["prob_draw"] +
            all_predictions["prob_away"]
        ) <= 100.5

    def test_synthetic_data_produces_valid_predictions(
        self,
        statistical_engine,
    ):
        """Verifica que datos sintéticos producen predicciones válidas."""
        for strength in ["weak", "medium", "strong"]:
            data = generate_synthetic_match_data(
                n_matches=5,
                team_strength=strength,
                seed=42,
            )

            result = statistical_engine.predict_match_result(data, data)

            # Todas las probabilidades deben ser positivas
            assert result["prob_home"] >= 0
            assert result["prob_draw"] >= 0
            assert result["prob_away"] >= 0

            # Lambda debe ser razonable
            assert 0.5 <= result["lambda_home"] <= 4.0
            assert 0.3 <= result["lambda_away"] <= 3.5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
