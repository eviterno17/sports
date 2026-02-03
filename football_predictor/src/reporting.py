"""
Generador de reportes formateados para presentación académica.

Este módulo proporciona funciones para generar reportes legibles
en formato de tabla para terminal y exportación a CSV.

Características:
- Tablas formateadas con tabulate
- Barras de confianza visuales
- Exportación a múltiples formatos
- Resúmenes ejecutivos
"""

from typing import Dict, List, Any, Optional
from datetime import datetime
import pandas as pd

try:
    from tabulate import tabulate
    TABULATE_AVAILABLE = True
except ImportError:
    TABULATE_AVAILABLE = False

from .utils import logger


class ReportGenerator:
    """
    Genera reportes en formato tabla para terminal y exportación.

    Esta clase produce reportes legibles y profesionales para
    presentaciones académicas y análisis de predicciones.

    Attributes:
        tablefmt: Formato de tabla (grid, simple, github, etc.)

    Example:
        >>> report = ReportGenerator()
        >>> report.print_full_analysis("Sunderland", "Burnley", data_home, data_away, predictions)
    """

    def __init__(self, tablefmt: str = "grid"):
        """
        Inicializa el generador de reportes.

        Args:
            tablefmt: Formato para tabulate (grid, simple, github, latex)
        """
        self.tablefmt = tablefmt

        if not TABULATE_AVAILABLE:
            logger.warning(
                "tabulate no está instalado. Usando formato simple. "
                "Instalar con: pip install tabulate"
            )

    def print_full_analysis(
        self,
        home_team: str,
        away_team: str,
        home_data: pd.DataFrame,
        away_data: pd.DataFrame,
        predictions: Dict[str, Any]
    ) -> None:
        """
        Imprime análisis completo con formato académico.

        Args:
            home_team: Nombre del equipo local
            away_team: Nombre del equipo visitante
            home_data: DataFrame con datos del local
            away_data: DataFrame con datos del visitante
            predictions: Diccionario con todas las predicciones
        """
        self._print_header(home_team, away_team)
        self._print_domain_matrix(home_team, away_team, home_data, away_data)
        self._print_market_predictions(predictions)
        self._print_efficiency_analysis(predictions)
        self._print_alerts(predictions)
        self._print_summary(predictions)
        self._print_footer()

    def _print_header(self, home_team: str, away_team: str) -> None:
        """Imprime el encabezado del reporte."""
        print("\n" + "=" * 75)
        print(f"   ANÁLISIS PREDICTIVO: {home_team.upper()} vs {away_team.upper()}")
        print(f"   Fecha de análisis: {datetime.now().strftime('%Y-%m-%d %H:%M')}")
        print(f"   Liga: EFL Championship | Temporada 2025-26")
        print("=" * 75)

    def _print_domain_matrix(
        self,
        home_team: str,
        away_team: str,
        home_data: pd.DataFrame,
        away_data: pd.DataFrame
    ) -> None:
        """Imprime la matriz de dominio."""
        print("\n" + "-" * 75)
        print("  TABLA 1: MATRIZ DE DOMINIO (Ultimos 5 partidos)")
        print("-" * 75)

        # Calcular métricas
        metrics = [
            ("Goles/Partido", "goals_for"),
            ("Goles Rec./Partido", "goals_against"),
            ("Tiros Totales", "shots_total"),
            ("Tiros al Arco", "shots_on_target"),
            ("Corners", "corners"),
            ("Posesion %", "possession"),
            ("Tarjetas Amar.", "yellow_cards"),
        ]

        data = []
        for label, col in metrics:
            if col in home_data.columns and col in away_data.columns:
                home_val = home_data[col].mean()
                away_val = away_data[col].mean()
                diff = home_val - away_val

                # Formatear según el tipo de métrica
                if col == "possession":
                    data.append([
                        label,
                        f"{home_val:.1f}%",
                        f"{away_val:.1f}%",
                        f"{diff:+.1f}%"
                    ])
                elif col in ["goals_for", "goals_against"]:
                    data.append([
                        label,
                        f"{home_val:.2f}",
                        f"{away_val:.2f}",
                        f"{diff:+.2f}"
                    ])
                else:
                    data.append([
                        label,
                        f"{home_val:.1f}",
                        f"{away_val:.1f}",
                        f"{diff:+.1f}"
                    ])

        headers = ["Metrica", f"{home_team} (u5p)", f"{away_team} (u5p)", "Diferencial"]
        self._print_table(data, headers)

    def _print_market_predictions(self, predictions: Dict[str, Any]) -> None:
        """Imprime las predicciones por mercado."""
        print("\n" + "-" * 75)
        print("  TABLA 2: PREDICCIONES POR MERCADO")
        print("-" * 75)

        # Determinar resultado principal
        probs = {
            "home": predictions.get("prob_home", 0),
            "draw": predictions.get("prob_draw", 0),
            "away": predictions.get("prob_away", 0),
        }
        max_outcome = max(probs, key=probs.get)
        outcome_map = {"home": "Victoria Local", "draw": "Empate", "away": "Victoria Visitante"}

        data = [
            [
                "1X2 (Resultado)",
                outcome_map[max_outcome],
                f"H:{probs['home']}% | X:{probs['draw']}% | A:{probs['away']}%",
                self._get_confidence_bar(probs[max_outcome])
            ],
            [
                "Over/Under 2.5",
                f"{'Over' if predictions.get('prob_over_25', 0) > 50 else 'Under'} 2.5",
                f"{predictions.get('prob_over_25', 0)}%",
                self._get_confidence_bar(predictions.get("prob_over_25", 50))
            ],
            [
                "BTTS",
                f"{'Si' if predictions.get('prob_btts', 0) > 50 else 'No'}",
                f"{predictions.get('prob_btts', 0)}%",
                self._get_confidence_bar(predictions.get("prob_btts", 50))
            ],
            [
                "Corners Total",
                f"Linea: {predictions.get('total_corners', 'N/A')}",
                predictions.get("corners_line", "N/A"),
                predictions.get("corners_confidence", "Media")
            ],
            [
                "Booking Points",
                f"{predictions.get('total_booking_points', 'N/A')} BP",
                predictions.get("friction_level", "N/A")[:30],
                "Ver analisis"
            ],
        ]

        headers = ["Mercado", "Prediccion", "Prob/Linea", "Confianza"]
        self._print_table(data, headers)

    def _print_efficiency_analysis(self, predictions: Dict[str, Any]) -> None:
        """Imprime análisis de eficiencia ofensiva."""
        home_eff = predictions.get("home_efficiency", {})
        away_eff = predictions.get("away_efficiency", {})

        if not home_eff and not away_eff:
            return

        print("\n" + "-" * 75)
        print("  TABLA 3: ANALISIS DE EFICIENCIA OFENSIVA")
        print("-" * 75)

        data = [
            [
                "Tasa de Conversion",
                f"{home_eff.get('conversion_rate', 'N/A')}%",
                f"{away_eff.get('conversion_rate', 'N/A')}%",
            ],
            [
                "Precision de Tiros",
                f"{home_eff.get('shot_accuracy', 'N/A')}%",
                f"{away_eff.get('shot_accuracy', 'N/A')}%",
            ],
            [
                "Nivel Eficiencia",
                home_eff.get("efficiency_level", "N/A"),
                away_eff.get("efficiency_level", "N/A"),
            ],
            [
                "Senal Regresion",
                home_eff.get("regression_signal", "N/A"),
                away_eff.get("regression_signal", "N/A"),
            ],
            [
                "xG Aproximado",
                f"{home_eff.get('xg_approximate', 'N/A')}",
                f"{away_eff.get('xg_approximate', 'N/A')}",
            ],
            [
                "Sobre/Bajo rend.",
                f"{home_eff.get('goal_overperformance', 'N/A'):+.2f}" if isinstance(home_eff.get('goal_overperformance'), (int, float)) else "N/A",
                f"{away_eff.get('goal_overperformance', 'N/A'):+.2f}" if isinstance(away_eff.get('goal_overperformance'), (int, float)) else "N/A",
            ],
        ]

        headers = ["Metrica", "Local", "Visitante"]
        self._print_table(data, headers)

    def _print_alerts(self, predictions: Dict[str, Any]) -> None:
        """Imprime alertas y advertencias."""
        warnings = predictions.get("warnings", [])

        if not warnings:
            return

        print("\n" + "-" * 75)
        print("  ALERTAS DE REGRESION")
        print("-" * 75)

        for warning in warnings:
            print(f"  {warning}")

    def _print_summary(self, predictions: Dict[str, Any]) -> None:
        """Imprime resumen ejecutivo."""
        print("\n" + "-" * 75)
        print("  RESUMEN EJECUTIVO")
        print("-" * 75)

        print(f"\n  Resultado mas probable: {predictions.get('most_likely_score', 'N/A')}")
        print(f"  Lambda Local: {predictions.get('lambda_home', 'N/A')} goles esperados")
        print(f"  Lambda Visitante: {predictions.get('lambda_away', 'N/A')} goles esperados")

        # Fuerzas
        print(f"\n  Fuerzas del Local:")
        print(f"    - Ataque: {predictions.get('home_attack_strength', 'N/A')}")
        print(f"    - Defensa: {predictions.get('home_defense_strength', 'N/A')}")

        print(f"\n  Fuerzas del Visitante:")
        print(f"    - Ataque: {predictions.get('away_attack_strength', 'N/A')}")
        print(f"    - Defensa: {predictions.get('away_defense_strength', 'N/A')}")

    def _print_footer(self) -> None:
        """Imprime pie del reporte."""
        print("\n" + "=" * 75)
        print("  Modelo: Poisson Bivariado | Ref: Dixon & Coles (1997)")
        print("  Nota: Predicciones con fines academicos. No constituyen consejo de apuestas.")
        print("=" * 75 + "\n")

    def _print_table(
        self,
        data: List[List[Any]],
        headers: List[str]
    ) -> None:
        """
        Imprime tabla formateada.

        Args:
            data: Datos de la tabla
            headers: Encabezados de columnas
        """
        if TABULATE_AVAILABLE:
            print(tabulate(data, headers=headers, tablefmt=self.tablefmt))
        else:
            # Formato simple sin tabulate
            # Calcular anchos de columna
            widths = [len(h) for h in headers]
            for row in data:
                for i, cell in enumerate(row):
                    widths[i] = max(widths[i], len(str(cell)))

            # Imprimir encabezado
            header_row = " | ".join(
                h.ljust(widths[i]) for i, h in enumerate(headers)
            )
            print(header_row)
            print("-" * len(header_row))

            # Imprimir filas
            for row in data:
                row_str = " | ".join(
                    str(cell).ljust(widths[i]) for i, cell in enumerate(row)
                )
                print(row_str)

    def _get_confidence_bar(self, percentage: float) -> str:
        """
        Genera barra visual de confianza.

        Args:
            percentage: Porcentaje de confianza

        Returns:
            Barra visual con porcentaje
        """
        if percentage is None:
            return "[----------] N/A"

        filled = int(percentage / 10)
        filled = max(0, min(10, filled))
        bar = "[" + "#" * filled + "-" * (10 - filled) + "]"
        return f"{bar} {percentage:.0f}%"

    def generate_latex_table(
        self,
        predictions: Dict[str, Any],
        home_team: str,
        away_team: str
    ) -> str:
        """
        Genera tabla en formato LaTeX para documentos académicos.

        Args:
            predictions: Diccionario con predicciones
            home_team: Nombre del equipo local
            away_team: Nombre del equipo visitante

        Returns:
            String con tabla en formato LaTeX
        """
        latex = r"""
\begin{table}[h]
\centering
\caption{Predicciones para %s vs %s}
\begin{tabular}{|l|c|c|}
\hline
\textbf{Mercado} & \textbf{Predicción} & \textbf{Probabilidad} \\
\hline
Victoria Local & %s & %.1f\%% \\
Empate & %s & %.1f\%% \\
Victoria Visitante & %s & %.1f\%% \\
\hline
Over 2.5 & %s & %.1f\%% \\
BTTS & %s & %.1f\%% \\
\hline
\end{tabular}
\label{tab:pred_%s_%s}
\end{table}
""" % (
            home_team, away_team,
            home_team, predictions.get("prob_home", 0),
            "Empate", predictions.get("prob_draw", 0),
            away_team, predictions.get("prob_away", 0),
            "Sí" if predictions.get("prob_over_25", 0) > 50 else "No",
            predictions.get("prob_over_25", 0),
            "Sí" if predictions.get("prob_btts", 0) > 50 else "No",
            predictions.get("prob_btts", 0),
            home_team.lower().replace(" ", "_"),
            away_team.lower().replace(" ", "_"),
        )

        return latex

    def export_to_csv(
        self,
        predictions: Dict[str, Any],
        filename: str,
        home_team: str = "",
        away_team: str = ""
    ) -> str:
        """
        Exporta predicciones a CSV.

        Args:
            predictions: Diccionario con predicciones
            filename: Ruta del archivo de salida
            home_team: Nombre del equipo local
            away_team: Nombre del equipo visitante

        Returns:
            Ruta del archivo generado
        """
        # Preparar datos
        export_data = {
            "home_team": home_team,
            "away_team": away_team,
            "analysis_date": datetime.now().isoformat(),
            "prob_home": predictions.get("prob_home"),
            "prob_draw": predictions.get("prob_draw"),
            "prob_away": predictions.get("prob_away"),
            "lambda_home": predictions.get("lambda_home"),
            "lambda_away": predictions.get("lambda_away"),
            "most_likely_score": predictions.get("most_likely_score"),
            "prob_over_25": predictions.get("prob_over_25"),
            "prob_btts": predictions.get("prob_btts"),
            "total_corners": predictions.get("total_corners"),
            "total_booking_points": predictions.get("total_booking_points"),
        }

        df = pd.DataFrame([export_data])
        df.to_csv(filename, index=False)

        logger.info(f"Predicciones exportadas a: {filename}")
        return filename

    def print_score_matrix(
        self,
        predictions: Dict[str, Any],
        home_team: str,
        away_team: str
    ) -> None:
        """
        Imprime matriz de probabilidades de resultados.

        Args:
            predictions: Diccionario con predicciones
            home_team: Nombre del equipo local
            away_team: Nombre del equipo visitante
        """
        matrix = predictions.get("score_matrix")
        if not matrix:
            print("Matriz de resultados no disponible")
            return

        print("\n" + "-" * 50)
        print(f"  MATRIZ DE RESULTADOS (Probabilidad %)")
        print(f"  {home_team} (filas) vs {away_team} (columnas)")
        print("-" * 50)

        # Encabezados
        header = "     " + "".join(f"  {i}   " for i in range(len(matrix[0])))
        print(header)

        for i, row in enumerate(matrix):
            row_str = f"  {i}  "
            for prob in row:
                prob_pct = prob * 100
                if prob_pct >= 5:
                    row_str += f" {prob_pct:5.1f}"
                else:
                    row_str += f" {prob_pct:5.2f}"
            print(row_str)

    def generate_summary_text(
        self,
        predictions: Dict[str, Any],
        home_team: str,
        away_team: str
    ) -> str:
        """
        Genera resumen textual de la predicción.

        Args:
            predictions: Diccionario con predicciones
            home_team: Nombre del equipo local
            away_team: Nombre del equipo visitante

        Returns:
            Texto con resumen de la predicción
        """
        # Determinar favorito
        probs = {
            "home": predictions.get("prob_home", 0),
            "draw": predictions.get("prob_draw", 0),
            "away": predictions.get("prob_away", 0),
        }
        max_outcome = max(probs, key=probs.get)

        if max_outcome == "home":
            favorite = home_team
            prob = probs["home"]
        elif max_outcome == "away":
            favorite = away_team
            prob = probs["away"]
        else:
            favorite = "Empate"
            prob = probs["draw"]

        summary = f"""
RESUMEN DE PREDICCION: {home_team} vs {away_team}
{'='*50}

El modelo predice una {'victoria de ' + favorite if max_outcome != 'draw' else favorite}
con {prob:.1f}% de probabilidad.

Resultado mas probable: {predictions.get('most_likely_score', 'N/A')}

Goles esperados:
- {home_team}: {predictions.get('lambda_home', 'N/A')}
- {away_team}: {predictions.get('lambda_away', 'N/A')}

Mercados secundarios:
- Over 2.5: {predictions.get('prob_over_25', 'N/A')}%
- BTTS: {predictions.get('prob_btts', 'N/A')}%
- Corners esperados: {predictions.get('total_corners', 'N/A')}
- Booking Points: {predictions.get('total_booking_points', 'N/A')}
"""

        return summary
