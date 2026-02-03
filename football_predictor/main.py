#!/usr/bin/env python3
"""
Sistema de Predicción de Fútbol Multivariable
=============================================

Orquestador principal que coordina todos los módulos del sistema de predicción.

Este script demuestra el flujo completo:
1. Extracción de datos (API o sintéticos)
2. Análisis estadístico con 4 modelos
3. Generación de reportes
4. Almacenamiento de predicciones

Ejemplo de uso:
    python main.py
    python main.py --team1 "Sunderland" --team2 "Burnley"
    python main.py --synthetic  # Forzar datos sintéticos

Autor: Tesis de Grado
Fecha: 2026
"""

import argparse
import sys
from datetime import datetime
from typing import Optional

from src.api_client import DataExtractor, APIConfig
from src.synthetic_data import generate_synthetic_match_data
from src.statistical_models import StatisticalEngine
from src.storage import DataStorage
from src.reporting import ReportGenerator
from config import (
    get_api_key,
    get_team_id,
    get_league_avg_goals,
    CURRENT_SEASON,
    MODEL_CONFIG,
    REPORT_CONFIG,
    validate_config,
)


def main(
    home_team: str = "Sunderland",
    away_team: str = "Burnley",
    force_synthetic: bool = False,
    league: str = "championship",
    matches_to_analyze: int = 5,
    show_matrix: bool = False,
) -> None:
    """
    Función principal del sistema de predicción.

    Args:
        home_team: Nombre del equipo local
        away_team: Nombre del equipo visitante
        force_synthetic: Forzar uso de datos sintéticos
        league: Liga del partido
        matches_to_analyze: Número de partidos a analizar
        show_matrix: Mostrar matriz de probabilidades
    """
    print("\n" + "=" * 75)
    print("   SISTEMA DE PREDICCION DE FUTBOL MULTIVARIABLE")
    print("   Tesis de Grado - Motor Estadistico con API-Football")
    print("=" * 75)

    # Validar configuración
    if not validate_config():
        print("\nError: Configuracion invalida. Revise config.py")
        sys.exit(1)

    # Inicializar componentes
    print("\n[1/5] Inicializando componentes...")

    api_key = get_api_key()
    extractor = DataExtractor(api_key=api_key if not force_synthetic else "")
    engine = StatisticalEngine(
        league_avg_goals=get_league_avg_goals(league),
        home_advantage=MODEL_CONFIG["home_advantage"],
        league_name=league,
    )
    storage = DataStorage()
    report = ReportGenerator(tablefmt=REPORT_CONFIG["table_format"])

    # Obtener IDs de equipos
    home_id = get_team_id(home_team) or 71  # Default Sunderland
    away_id = get_team_id(away_team) or 44  # Default Burnley

    # Extraer datos
    print(f"\n[2/5] Extrayendo datos de {home_team}...")

    if force_synthetic:
        print("      (Modo sintetico activado)")
        home_data = generate_synthetic_match_data(
            n_matches=matches_to_analyze,
            team_strength="medium",
            team_name=home_team,
            seed=42,  # Para reproducibilidad
        )
    else:
        home_data = extractor.get_team_last_matches(
            team_id=home_id,
            n=matches_to_analyze,
            season=CURRENT_SEASON,
        )

    # Guardar datos
    storage.save_team_matches(home_team, home_data, CURRENT_SEASON)

    is_synthetic = home_data.get("is_synthetic", [True])[0] if "is_synthetic" in home_data.columns else True
    print(f"      Datos obtenidos: {len(home_data)} partidos")
    print(f"      Fuente: {'Sinteticos' if is_synthetic else 'API-Football'}")

    print(f"\n[3/5] Extrayendo datos de {away_team}...")

    if force_synthetic:
        away_data = generate_synthetic_match_data(
            n_matches=matches_to_analyze,
            team_strength="strong",  # Burnley generalmente fuerte en Championship
            team_name=away_team,
            seed=123,  # Semilla diferente
        )
    else:
        away_data = extractor.get_team_last_matches(
            team_id=away_id,
            n=matches_to_analyze,
            season=CURRENT_SEASON,
        )

    storage.save_team_matches(away_team, away_data, CURRENT_SEASON)

    is_synthetic_away = away_data.get("is_synthetic", [True])[0] if "is_synthetic" in away_data.columns else True
    print(f"      Datos obtenidos: {len(away_data)} partidos")
    print(f"      Fuente: {'Sinteticos' if is_synthetic_away else 'API-Football'}")

    # Generar predicciones
    print("\n[4/5] Calculando predicciones con modelos estadisticos...")

    # Modelo 1: Resultado (Poisson Bivariado)
    print("      - Modelo Poisson para goles...")
    match_pred = engine.predict_match_result(home_data, away_data)

    # Modelo 2: Córners
    print("      - Modelo de corners...")
    corners_pred = engine.predict_corners(
        home_data,
        away_data,
        home_is_favorite=(match_pred["prob_home"] > 45),
    )

    # Modelo 3: Tarjetas (Booking Points)
    print("      - Modelo de tarjetas...")
    cards_pred = engine.predict_booking_points(
        home_data,
        away_data,
        referee_factor=1.05,  # Factor ligeramente alto para Championship
    )

    # Modelo 4: Eficiencia Ofensiva
    print("      - Analisis de eficiencia...")
    home_efficiency = engine.analyze_conversion_efficiency(home_data)
    away_efficiency = engine.analyze_conversion_efficiency(away_data)

    # Combinar todas las predicciones
    all_predictions = {
        **match_pred,
        "total_corners": corners_pred["total_corners"],
        "corners_line": corners_pred["line_suggestion"],
        "corners_confidence": corners_pred["confidence"],
        "total_booking_points": cards_pred["total_booking_points"],
        "friction_level": cards_pred["friction_level"],
        "home_efficiency": home_efficiency,
        "away_efficiency": away_efficiency,
        "warnings": home_efficiency.get("warnings", []) + away_efficiency.get("warnings", []),
    }

    # Generar reporte
    print("\n[5/5] Generando reporte...")

    report.print_full_analysis(
        home_team,
        away_team,
        home_data,
        away_data,
        all_predictions,
    )

    # Mostrar matriz de probabilidades si se solicita
    if show_matrix or REPORT_CONFIG.get("show_score_matrix"):
        report.print_score_matrix(all_predictions, home_team, away_team)

    # Guardar predicción
    match_date = datetime.now().strftime("%Y-%m-%d")
    output_path = storage.save_prediction(
        home_team,
        away_team,
        match_date,
        all_predictions,
    )

    print(f"\n  Prediccion guardada en: {output_path}")

    # Exportar a CSV si está configurado
    if REPORT_CONFIG.get("auto_export_csv"):
        csv_path = output_path.replace(".csv", "_export.csv")
        report.export_to_csv(
            all_predictions,
            csv_path,
            home_team,
            away_team,
        )

    # Mostrar estado de la API
    if not force_synthetic and api_key:
        api_status = extractor.get_api_status()
        print(f"\n  Estado API: {api_status['requests_remaining']} requests restantes hoy")

    # Resumen final
    print("\n" + "=" * 75)
    print("   PREDICCION COMPLETADA")
    print(f"   Partido: {home_team} vs {away_team}")
    print(f"   Resultado mas probable: {all_predictions['most_likely_score']}")
    print(f"   Probabilidades: H:{all_predictions['prob_home']}% X:{all_predictions['prob_draw']}% A:{all_predictions['prob_away']}%")
    print("=" * 75 + "\n")

    return all_predictions


def parse_arguments():
    """Parsea argumentos de línea de comandos."""
    parser = argparse.ArgumentParser(
        description="Sistema de Prediccion de Futbol Multivariable",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  python main.py
  python main.py --team1 "Leeds" --team2 "Sheffield United"
  python main.py --synthetic
  python main.py --league premier_league --matches 10
        """,
    )

    parser.add_argument(
        "--team1", "--home",
        type=str,
        default="Sunderland",
        help="Equipo local (default: Sunderland)",
    )

    parser.add_argument(
        "--team2", "--away",
        type=str,
        default="Burnley",
        help="Equipo visitante (default: Burnley)",
    )

    parser.add_argument(
        "--synthetic", "-s",
        action="store_true",
        help="Forzar uso de datos sinteticos",
    )

    parser.add_argument(
        "--league", "-l",
        type=str,
        default="championship",
        choices=["championship", "premier_league", "la_liga", "bundesliga"],
        help="Liga del partido (default: championship)",
    )

    parser.add_argument(
        "--matches", "-m",
        type=int,
        default=5,
        help="Numero de partidos a analizar (default: 5)",
    )

    parser.add_argument(
        "--matrix",
        action="store_true",
        help="Mostrar matriz de probabilidades de resultados",
    )

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()

    main(
        home_team=args.team1,
        away_team=args.team2,
        force_synthetic=args.synthetic,
        league=args.league,
        matches_to_analyze=args.matches,
        show_matrix=args.matrix,
    )
