"""
Football Predictor - Sistema de Predicción Multivariable
=========================================================

Módulos disponibles:
- api_client: Cliente para API-Football con cache y fallback
- synthetic_data: Generador de datos sintéticos estadísticamente realistas
- statistical_models: Motor de predicción con 4 modelos estadísticos
- storage: Sistema de almacenamiento en CSV
- reporting: Generador de reportes formateados

Autor: Tesis de Grado
Versión: 1.0.0
"""

from .api_client import DataExtractor, APIConfig
from .synthetic_data import generate_synthetic_match_data
from .statistical_models import StatisticalEngine
from .storage import DataStorage
from .reporting import ReportGenerator

__version__ = "1.0.0"
__all__ = [
    "DataExtractor",
    "APIConfig",
    "generate_synthetic_match_data",
    "StatisticalEngine",
    "DataStorage",
    "ReportGenerator",
]
