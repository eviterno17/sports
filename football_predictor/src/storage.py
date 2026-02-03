"""
Sistema de almacenamiento para datos de partidos y predicciones.

Este módulo gestiona la persistencia de datos en formato CSV para:
- Evitar consumir requests innecesarios de la API
- Mantener histórico de predicciones para análisis posterior
- Facilitar la reproducibilidad de resultados

Estructura de directorios:
./data/
├── raw/              # Datos crudos de la API
├── processed/        # Datos procesados y métricas
└── predictions/      # Predicciones generadas
"""

import os
import json
from typing import Dict, List, Optional, Any
from datetime import datetime
from pathlib import Path

import pandas as pd

from .utils import logger


class DataStorage:
    """
    Gestiona almacenamiento local de datos extraídos y predicciones.

    Esta clase proporciona métodos para guardar y cargar datos en formato CSV,
    manteniendo una estructura organizada y consistente.

    Attributes:
        base_dir: Directorio base para almacenamiento

    Example:
        >>> storage = DataStorage("./data")
        >>> storage.save_team_matches("sunderland", df, 2025)
        >>> loaded = storage.load_team_matches("sunderland", 2025)
    """

    def __init__(self, base_dir: str = "./data"):
        """
        Inicializa el sistema de almacenamiento.

        Args:
            base_dir: Directorio base para todos los datos
        """
        self.base_dir = Path(base_dir)
        self._create_directories()
        logger.info(f"DataStorage inicializado en: {self.base_dir}")

    def _create_directories(self) -> None:
        """Crea la estructura de directorios necesaria."""
        directories = [
            self.base_dir / "raw",
            self.base_dir / "processed",
            self.base_dir / "predictions",
            self.base_dir / "cache",
        ]

        for directory in directories:
            directory.mkdir(parents=True, exist_ok=True)

    def save_team_matches(
        self,
        team_name: str,
        data: pd.DataFrame,
        season: int
    ) -> str:
        """
        Guarda partidos de un equipo en CSV.

        Args:
            team_name: Nombre del equipo (se convierte a minúsculas)
            data: DataFrame con datos de partidos
            season: Temporada (año de inicio)

        Returns:
            Ruta del archivo guardado
        """
        filename = f"matches_{team_name.lower().replace(' ', '_')}_{season}.csv"
        path = self.base_dir / "raw" / filename

        data.to_csv(path, index=False)
        logger.info(f"Datos guardados: {path} ({len(data)} partidos)")

        return str(path)

    def load_team_matches(
        self,
        team_name: str,
        season: int
    ) -> Optional[pd.DataFrame]:
        """
        Carga partidos de un equipo desde CSV.

        Args:
            team_name: Nombre del equipo
            season: Temporada

        Returns:
            DataFrame con datos o None si no existe
        """
        filename = f"matches_{team_name.lower().replace(' ', '_')}_{season}.csv"
        path = self.base_dir / "raw" / filename

        if path.exists():
            df = pd.read_csv(path)
            logger.info(f"Datos cargados: {path} ({len(df)} partidos)")
            return df

        logger.warning(f"Archivo no encontrado: {path}")
        return None

    def save_prediction(
        self,
        home_team: str,
        away_team: str,
        date: str,
        predictions: Dict[str, Any]
    ) -> str:
        """
        Guarda predicción con timestamp.

        Args:
            home_team: Nombre del equipo local
            away_team: Nombre del equipo visitante
            date: Fecha del partido (YYYY-MM-DD)
            predictions: Diccionario con todas las predicciones

        Returns:
            Ruta del archivo guardado
        """
        # Limpiar nombres para el filename
        home_clean = home_team.lower().replace(" ", "_")
        away_clean = away_team.lower().replace(" ", "_")
        date_clean = date.replace("-", "")

        # Añadir metadatos
        predictions_with_meta = {
            "home_team": home_team,
            "away_team": away_team,
            "match_date": date,
            "prediction_timestamp": datetime.now().isoformat(),
            **self._flatten_dict(predictions),
        }

        filename = f"prediction_{home_clean}_vs_{away_clean}_{date_clean}.csv"
        path = self.base_dir / "predictions" / filename

        # Guardar como CSV de una fila
        df = pd.DataFrame([predictions_with_meta])
        df.to_csv(path, index=False)

        # También guardar versión JSON para datos anidados
        json_path = path.with_suffix(".json")
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(predictions_with_meta, f, indent=2, ensure_ascii=False)

        logger.info(f"Predicción guardada: {path}")
        return str(path)

    def load_prediction(
        self,
        home_team: str,
        away_team: str,
        date: str
    ) -> Optional[Dict[str, Any]]:
        """
        Carga una predicción guardada.

        Args:
            home_team: Nombre del equipo local
            away_team: Nombre del equipo visitante
            date: Fecha del partido

        Returns:
            Diccionario con predicciones o None si no existe
        """
        home_clean = home_team.lower().replace(" ", "_")
        away_clean = away_team.lower().replace(" ", "_")
        date_clean = date.replace("-", "")

        json_path = (
            self.base_dir / "predictions" /
            f"prediction_{home_clean}_vs_{away_clean}_{date_clean}.json"
        )

        if json_path.exists():
            with open(json_path, "r", encoding="utf-8") as f:
                return json.load(f)

        return None

    def save_processed_metrics(
        self,
        team_name: str,
        metrics: Dict[str, Any]
    ) -> str:
        """
        Guarda métricas procesadas de un equipo.

        Args:
            team_name: Nombre del equipo
            metrics: Diccionario con métricas calculadas

        Returns:
            Ruta del archivo guardado
        """
        filename = f"metrics_{team_name.lower().replace(' ', '_')}.json"
        path = self.base_dir / "processed" / filename

        with open(path, "w", encoding="utf-8") as f:
            json.dump(metrics, f, indent=2, ensure_ascii=False)

        logger.info(f"Métricas guardadas: {path}")
        return str(path)

    def list_predictions(
        self,
        team_name: Optional[str] = None
    ) -> List[Dict[str, str]]:
        """
        Lista todas las predicciones guardadas.

        Args:
            team_name: Filtrar por nombre de equipo (opcional)

        Returns:
            Lista de diccionarios con info de cada predicción
        """
        predictions_dir = self.base_dir / "predictions"
        predictions = []

        for file in predictions_dir.glob("prediction_*.json"):
            parts = file.stem.replace("prediction_", "").split("_vs_")

            if len(parts) == 2:
                home = parts[0].replace("_", " ").title()
                away_parts = parts[1].rsplit("_", 1)

                if len(away_parts) == 2:
                    away = away_parts[0].replace("_", " ").title()
                    date = away_parts[1]

                    # Filtrar por equipo si se especifica
                    if team_name:
                        team_lower = team_name.lower()
                        if (team_lower not in home.lower() and
                                team_lower not in away.lower()):
                            continue

                    predictions.append({
                        "home_team": home,
                        "away_team": away,
                        "date": f"{date[:4]}-{date[4:6]}-{date[6:]}",
                        "file": str(file),
                    })

        return sorted(predictions, key=lambda x: x["date"], reverse=True)

    def get_prediction_history(
        self,
        limit: int = 10
    ) -> pd.DataFrame:
        """
        Obtiene historial de predicciones en formato DataFrame.

        Args:
            limit: Número máximo de predicciones a retornar

        Returns:
            DataFrame con historial de predicciones
        """
        predictions = self.list_predictions()[:limit]

        if not predictions:
            return pd.DataFrame()

        data = []
        for pred_info in predictions:
            pred = self.load_prediction(
                pred_info["home_team"],
                pred_info["away_team"],
                pred_info["date"]
            )
            if pred:
                data.append({
                    "home_team": pred.get("home_team"),
                    "away_team": pred.get("away_team"),
                    "date": pred.get("match_date"),
                    "prob_home": pred.get("prob_home"),
                    "prob_draw": pred.get("prob_draw"),
                    "prob_away": pred.get("prob_away"),
                    "most_likely_score": pred.get("most_likely_score"),
                    "total_corners": pred.get("total_corners"),
                    "total_booking_points": pred.get("total_booking_points"),
                })

        return pd.DataFrame(data)

    def cleanup_old_cache(self, days: int = 7) -> int:
        """
        Elimina archivos de cache antiguos.

        Args:
            days: Eliminar archivos más antiguos que estos días

        Returns:
            Número de archivos eliminados
        """
        import time

        cache_dir = self.base_dir / "cache"
        cutoff = time.time() - (days * 86400)
        deleted = 0

        for file in cache_dir.iterdir():
            if file.is_file() and file.stat().st_mtime < cutoff:
                file.unlink()
                deleted += 1

        if deleted > 0:
            logger.info(f"Cache limpiado: {deleted} archivos eliminados")

        return deleted

    def export_all_predictions_csv(self, output_path: str) -> str:
        """
        Exporta todas las predicciones a un único CSV.

        Args:
            output_path: Ruta del archivo de salida

        Returns:
            Ruta del archivo generado
        """
        df = self.get_prediction_history(limit=1000)

        if df.empty:
            logger.warning("No hay predicciones para exportar")
            return ""

        df.to_csv(output_path, index=False)
        logger.info(f"Exportadas {len(df)} predicciones a: {output_path}")

        return output_path

    def _flatten_dict(
        self,
        d: Dict[str, Any],
        parent_key: str = "",
        sep: str = "_"
    ) -> Dict[str, Any]:
        """
        Aplana un diccionario anidado.

        Args:
            d: Diccionario a aplanar
            parent_key: Prefijo para las claves
            sep: Separador entre niveles

        Returns:
            Diccionario aplanado
        """
        items: List[tuple] = []

        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k

            if isinstance(v, dict):
                items.extend(self._flatten_dict(v, new_key, sep).items())
            elif isinstance(v, list):
                # Convertir listas a string para CSV
                if v and isinstance(v[0], (dict, list)):
                    items.append((new_key, json.dumps(v)))
                else:
                    items.append((new_key, str(v)))
            else:
                items.append((new_key, v))

        return dict(items)

    def get_storage_stats(self) -> Dict[str, Any]:
        """
        Obtiene estadísticas del almacenamiento.

        Returns:
            Diccionario con estadísticas de uso
        """
        stats = {
            "raw_files": len(list((self.base_dir / "raw").glob("*.csv"))),
            "processed_files": len(list((self.base_dir / "processed").glob("*"))),
            "predictions": len(list((self.base_dir / "predictions").glob("*.json"))),
            "cache_files": len(list((self.base_dir / "cache").glob("*"))),
            "total_size_mb": 0,
        }

        # Calcular tamaño total
        for subdir in ["raw", "processed", "predictions", "cache"]:
            dir_path = self.base_dir / subdir
            for file in dir_path.iterdir():
                if file.is_file():
                    stats["total_size_mb"] += file.stat().st_size

        stats["total_size_mb"] = round(stats["total_size_mb"] / (1024 * 1024), 2)

        return stats
