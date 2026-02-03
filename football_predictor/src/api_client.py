"""
Cliente para API-Football con manejo de errores y fallback a datos sintéticos.

Este módulo proporciona una interfaz robusta para interactuar con la API de
API-Football (api-sports.io), incluyendo:
- Rate limiting automático (respeta límite de 100 req/día en plan gratuito)
- Reintentos con backoff exponencial
- Sistema de cache local en CSV
- Fallback automático a datos sintéticos

Referencias API:
- Documentación: https://www.api-football.com/documentation-v3
- Base URL: https://v3.football.api-sports.io/
"""

import os
import time
import json
from typing import Dict, List, Optional, Any
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

import requests
import pandas as pd

from .utils import (
    LEAGUE_IDS,
    TEAM_IDS,
    get_stat_value,
    parse_percentage,
    logger,
)
from .synthetic_data import generate_synthetic_match_data


@dataclass
class APIConfig:
    """Configuración para la API de API-Football."""

    base_url: str = "https://v3.football.api-sports.io"
    api_key: str = ""
    max_retries: int = 3
    retry_delay: float = 2.0
    requests_per_day: int = 100
    requests_per_minute: int = 10
    timeout: int = 30


@dataclass
class APIStatus:
    """Estado actual de uso de la API."""

    requests_remaining: int = 100
    requests_used_today: int = 0
    last_request_time: Optional[datetime] = None
    errors: List[str] = field(default_factory=list)


class DataExtractor:
    """
    Cliente para API-Football con manejo de errores y fallback a datos sintéticos.

    Características:
    - Rate limiting automático
    - Cache local en CSV para evitar llamadas repetidas
    - Fallback a datos sintéticos si la API falla
    - Logging estructurado de todas las operaciones

    Attributes:
        config: Configuración de la API
        status: Estado actual de uso
        cache_dir: Directorio para almacenar cache

    Example:
        >>> extractor = DataExtractor(api_key="tu_api_key")
        >>> data = extractor.get_team_last_matches(team_id=71, n=5)
        >>> print(data.head())
    """

    def __init__(
        self,
        api_key: str,
        cache_dir: str = "./data/cache",
        config: Optional[APIConfig] = None
    ):
        """
        Inicializa el cliente de API-Football.

        Args:
            api_key: Clave de API de API-Football
            cache_dir: Directorio para cache local
            config: Configuración personalizada (opcional)
        """
        self.config = config or APIConfig()
        self.config.api_key = api_key
        self.cache_dir = Path(cache_dir)
        self.status = APIStatus()

        # Crear directorio de cache si no existe
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # Headers para todas las peticiones
        self._headers = {
            "x-rapidapi-key": self.config.api_key,
            "x-rapidapi-host": "v3.football.api-sports.io",
        }

        logger.info(f"DataExtractor inicializado. Cache en: {self.cache_dir}")

    def get_team_last_matches(
        self,
        team_id: int,
        n: int = 5,
        season: int = 2025
    ) -> pd.DataFrame:
        """
        Obtiene los últimos N partidos de un equipo.

        Primero intenta cargar desde cache, luego desde la API,
        y finalmente genera datos sintéticos como fallback.

        Args:
            team_id: ID del equipo en API-Football
            n: Número de partidos a obtener
            season: Temporada (año de inicio)

        Returns:
            DataFrame con columnas:
            - match_id: ID del partido
            - date: Fecha del partido
            - home_team: Equipo local
            - away_team: Equipo visitante
            - goals_for: Goles marcados por el equipo
            - goals_against: Goles recibidos
            - shots_total: Tiros totales
            - shots_on_target: Tiros al arco
            - corners: Córners a favor
            - corners_against: Córners en contra
            - yellow_cards: Tarjetas amarillas
            - red_cards: Tarjetas rojas
            - possession: Porcentaje de posesión
            - is_home: Si jugó de local
            - is_synthetic: Indicador de dato sintético
        """
        # Intentar cargar desde cache
        cache_path = self.cache_dir / f"matches_{team_id}_{season}.csv"
        if cache_path.exists():
            logger.info(f"Cargando datos desde cache: {cache_path}")
            df = pd.read_csv(cache_path)
            return df.head(n)

        # Intentar obtener desde API
        if self.config.api_key and self._can_make_request():
            try:
                endpoint = f"/fixtures?team={team_id}&last={n}&season={season}"
                response = self._make_request(endpoint)

                if response and response.get("results", 0) > 0:
                    df = self._parse_fixtures_response(response, team_id)

                    # Guardar en cache
                    df.to_csv(cache_path, index=False)
                    logger.info(f"Datos guardados en cache: {cache_path}")

                    return df

            except Exception as e:
                logger.error(f"Error obteniendo datos de API: {e}")
                self.status.errors.append(str(e))

        # Fallback a datos sintéticos
        logger.warning(
            f"Usando datos sintéticos para team_id={team_id}. "
            f"Razón: API no disponible o sin API key"
        )

        team_name = self._get_team_name(team_id)
        team_strength = self._estimate_team_strength(team_id)

        return generate_synthetic_match_data(
            n_matches=n,
            team_strength=team_strength,
            team_name=team_name
        )

    def get_fixture_statistics(self, fixture_id: int) -> Dict[str, Any]:
        """
        Obtiene estadísticas detalladas de un partido específico.

        Args:
            fixture_id: ID del partido en API-Football

        Returns:
            Diccionario con estadísticas de ambos equipos
        """
        cache_path = self.cache_dir / f"stats_{fixture_id}.json"

        # Intentar cargar desde cache
        if cache_path.exists():
            with open(cache_path, "r") as f:
                return json.load(f)

        # Intentar obtener desde API
        if self.config.api_key and self._can_make_request():
            try:
                endpoint = f"/fixtures/statistics?fixture={fixture_id}"
                response = self._make_request(endpoint)

                if response and response.get("results", 0) > 0:
                    stats = self._parse_statistics_response(response)

                    # Guardar en cache
                    with open(cache_path, "w") as f:
                        json.dump(stats, f)

                    return stats

            except Exception as e:
                logger.error(f"Error obteniendo estadísticas: {e}")

        # Retornar estadísticas vacías
        return {"home": {}, "away": {}, "is_synthetic": True}

    def get_head_to_head(
        self,
        team1_id: int,
        team2_id: int,
        n: int = 5
    ) -> pd.DataFrame:
        """
        Obtiene historial de enfrentamientos directos entre dos equipos.

        Args:
            team1_id: ID del primer equipo
            team2_id: ID del segundo equipo
            n: Número de partidos a obtener

        Returns:
            DataFrame con historial H2H
        """
        cache_path = self.cache_dir / f"h2h_{team1_id}_{team2_id}.csv"

        if cache_path.exists():
            logger.info(f"Cargando H2H desde cache: {cache_path}")
            return pd.read_csv(cache_path).head(n)

        if self.config.api_key and self._can_make_request():
            try:
                endpoint = f"/fixtures/headtohead?h2h={team1_id}-{team2_id}&last={n}"
                response = self._make_request(endpoint)

                if response and response.get("results", 0) > 0:
                    df = self._parse_h2h_response(response)
                    df.to_csv(cache_path, index=False)
                    return df

            except Exception as e:
                logger.error(f"Error obteniendo H2H: {e}")

        # Fallback a datos sintéticos
        from .synthetic_data import generate_head_to_head_data

        return generate_head_to_head_data(
            team1_name=self._get_team_name(team1_id),
            team2_name=self._get_team_name(team2_id),
            n_matches=n
        )

    def search_team(self, team_name: str) -> Optional[Dict]:
        """
        Busca un equipo por nombre en la API.

        Args:
            team_name: Nombre del equipo a buscar

        Returns:
            Información del equipo o None si no se encuentra
        """
        if not self.config.api_key or not self._can_make_request():
            logger.warning("API no disponible para búsqueda")
            return None

        try:
            endpoint = f"/teams?search={team_name}"
            response = self._make_request(endpoint)

            if response and response.get("results", 0) > 0:
                teams = response.get("response", [])
                if teams:
                    team = teams[0].get("team", {})
                    return {
                        "id": team.get("id"),
                        "name": team.get("name"),
                        "country": team.get("country"),
                        "logo": team.get("logo"),
                    }

        except Exception as e:
            logger.error(f"Error buscando equipo: {e}")

        return None

    def get_fixture_by_teams_and_date(
        self,
        team_id: int,
        date: str
    ) -> Optional[Dict]:
        """
        Busca un partido específico por equipo y fecha.

        Args:
            team_id: ID del equipo
            date: Fecha en formato YYYY-MM-DD

        Returns:
            Información del partido o None
        """
        if not self.config.api_key or not self._can_make_request():
            return None

        try:
            endpoint = f"/fixtures?team={team_id}&date={date}"
            response = self._make_request(endpoint)

            if response and response.get("results", 0) > 0:
                fixtures = response.get("response", [])
                if fixtures:
                    return self._parse_single_fixture(fixtures[0])

        except Exception as e:
            logger.error(f"Error buscando partido: {e}")

        return None

    def _make_request(
        self,
        endpoint: str,
        params: Optional[Dict] = None
    ) -> Optional[Dict]:
        """
        Realiza una petición a la API con manejo de errores.

        Implementa:
        - Headers con autenticación
        - Reintentos con backoff exponencial
        - Logging de requests restantes
        - Rate limiting

        Args:
            endpoint: Endpoint de la API (sin base URL)
            params: Parámetros adicionales de la petición

        Returns:
            Respuesta JSON de la API o None si falla

        Raises:
            Exception: Si se agota el límite diario de requests
        """
        if not self._can_make_request():
            raise Exception("Límite diario de requests agotado")

        url = f"{self.config.base_url}{endpoint}"

        for attempt in range(self.config.max_retries):
            try:
                # Rate limiting: esperar si es necesario
                self._wait_for_rate_limit()

                response = requests.get(
                    url,
                    headers=self._headers,
                    params=params,
                    timeout=self.config.timeout
                )

                # Actualizar estado de API
                self._update_api_status(response.headers)
                self.status.last_request_time = datetime.now()

                if response.status_code == 200:
                    data = response.json()

                    # Verificar errores en la respuesta
                    if data.get("errors"):
                        logger.error(f"Error de API: {data['errors']}")
                        return None

                    logger.info(
                        f"Request exitoso: {endpoint} "
                        f"(restantes: {self.status.requests_remaining})"
                    )
                    return data

                elif response.status_code == 429:
                    logger.warning("Rate limit alcanzado, esperando...")
                    time.sleep(60)

                else:
                    logger.error(
                        f"Error HTTP {response.status_code}: {response.text}"
                    )

            except requests.exceptions.Timeout:
                logger.warning(f"Timeout en intento {attempt + 1}")

            except requests.exceptions.RequestException as e:
                logger.error(f"Error de conexión: {e}")

            # Backoff exponencial
            if attempt < self.config.max_retries - 1:
                delay = self.config.retry_delay * (2 ** attempt)
                logger.info(f"Reintentando en {delay}s...")
                time.sleep(delay)

        return None

    def _can_make_request(self) -> bool:
        """Verifica si se puede realizar una petición."""
        return (
            self.status.requests_remaining > 0 and
            self.config.api_key != ""
        )

    def _wait_for_rate_limit(self) -> None:
        """Espera si es necesario para respetar el rate limit."""
        if self.status.last_request_time:
            elapsed = (datetime.now() - self.status.last_request_time).total_seconds()
            min_interval = 60 / self.config.requests_per_minute

            if elapsed < min_interval:
                wait_time = min_interval - elapsed
                logger.debug(f"Rate limit: esperando {wait_time:.2f}s")
                time.sleep(wait_time)

    def _update_api_status(self, headers: Dict) -> None:
        """Actualiza el estado de la API desde los headers de respuesta."""
        if "x-ratelimit-remaining" in headers:
            self.status.requests_remaining = int(headers["x-ratelimit-remaining"])

        if "x-ratelimit-requests-remaining" in headers:
            self.status.requests_remaining = int(
                headers["x-ratelimit-requests-remaining"]
            )

    def _parse_fixtures_response(
        self,
        response: Dict,
        team_id: int
    ) -> pd.DataFrame:
        """Parsea respuesta de fixtures a DataFrame."""
        fixtures = response.get("response", [])
        data = []

        for fixture in fixtures:
            fixture_info = fixture.get("fixture", {})
            teams = fixture.get("teams", {})
            goals = fixture.get("goals", {})
            score = fixture.get("score", {})

            home_team = teams.get("home", {})
            away_team = teams.get("away", {})

            is_home = home_team.get("id") == team_id

            # Determinar goles a favor y en contra
            home_goals = goals.get("home", 0) or 0
            away_goals = goals.get("away", 0) or 0

            if is_home:
                goals_for = home_goals
                goals_against = away_goals
            else:
                goals_for = away_goals
                goals_against = home_goals

            match_data = {
                "match_id": fixture_info.get("id"),
                "date": fixture_info.get("date", "")[:10],
                "home_team": home_team.get("name"),
                "away_team": away_team.get("name"),
                "team_name": home_team.get("name") if is_home else away_team.get("name"),
                "is_home": is_home,
                "goals_for": goals_for,
                "goals_against": goals_against,
                "home_goals": home_goals,
                "away_goals": away_goals,
                # Estadísticas default (se actualizarán con get_fixture_statistics)
                "shots_total": 12,
                "shots_on_target": 4,
                "corners": 5,
                "corners_against": 5,
                "yellow_cards": 2,
                "red_cards": 0,
                "possession": 50.0,
                "is_synthetic": False,
            }

            data.append(match_data)

        return pd.DataFrame(data)

    def _parse_statistics_response(self, response: Dict) -> Dict[str, Any]:
        """Parsea respuesta de estadísticas."""
        stats_list = response.get("response", [])
        result = {"home": {}, "away": {}, "is_synthetic": False}

        for i, team_stats in enumerate(stats_list):
            key = "home" if i == 0 else "away"
            stats = team_stats.get("statistics", [])

            result[key] = {
                "shots_total": get_stat_value(stats, "Total Shots") or 0,
                "shots_on_target": get_stat_value(stats, "Shots on Goal") or 0,
                "shots_off_target": get_stat_value(stats, "Shots off Goal") or 0,
                "shots_inside_box": get_stat_value(stats, "Shots insidebox") or 0,
                "corners": get_stat_value(stats, "Corner Kicks") or 0,
                "fouls": get_stat_value(stats, "Fouls") or 0,
                "yellow_cards": get_stat_value(stats, "Yellow Cards") or 0,
                "red_cards": get_stat_value(stats, "Red Cards") or 0,
                "possession": parse_percentage(
                    get_stat_value(stats, "Ball Possession")
                ),
                "passes_total": get_stat_value(stats, "Total passes") or 0,
                "passes_accurate": get_stat_value(stats, "Passes accurate") or 0,
            }

        return result

    def _parse_h2h_response(self, response: Dict) -> pd.DataFrame:
        """Parsea respuesta de head-to-head."""
        fixtures = response.get("response", [])
        data = []

        for fixture in fixtures:
            fixture_info = fixture.get("fixture", {})
            teams = fixture.get("teams", {})
            goals = fixture.get("goals", {})

            match_data = {
                "match_id": fixture_info.get("id"),
                "date": fixture_info.get("date", "")[:10],
                "home_team": teams.get("home", {}).get("name"),
                "away_team": teams.get("away", {}).get("name"),
                "home_goals": goals.get("home", 0) or 0,
                "away_goals": goals.get("away", 0) or 0,
                "is_synthetic": False,
            }

            data.append(match_data)

        return pd.DataFrame(data)

    def _parse_single_fixture(self, fixture: Dict) -> Dict:
        """Parsea un único fixture."""
        fixture_info = fixture.get("fixture", {})
        teams = fixture.get("teams", {})
        league = fixture.get("league", {})

        return {
            "fixture_id": fixture_info.get("id"),
            "date": fixture_info.get("date"),
            "home_team": teams.get("home", {}).get("name"),
            "away_team": teams.get("away", {}).get("name"),
            "home_team_id": teams.get("home", {}).get("id"),
            "away_team_id": teams.get("away", {}).get("id"),
            "league": league.get("name"),
            "league_id": league.get("id"),
        }

    def _get_team_name(self, team_id: int) -> str:
        """Obtiene el nombre del equipo desde el ID."""
        # Invertir el diccionario TEAM_IDS
        id_to_name = {v: k for k, v in TEAM_IDS.items()}
        return id_to_name.get(team_id, f"Team_{team_id}").title()

    def _estimate_team_strength(self, team_id: int) -> str:
        """Estima la fuerza del equipo basándose en el ID."""
        # En una implementación real, esto usaría posición en la tabla
        # Por ahora, usamos una heurística simple
        strong_teams = {44, 63}  # Burnley, Leeds
        weak_teams = {1077}  # Equipos menos conocidos

        if team_id in strong_teams:
            return "strong"
        elif team_id in weak_teams:
            return "weak"
        return "medium"

    def get_api_status(self) -> Dict[str, Any]:
        """Retorna el estado actual de uso de la API."""
        return {
            "requests_remaining": self.status.requests_remaining,
            "requests_used_today": self.status.requests_used_today,
            "last_request": (
                self.status.last_request_time.isoformat()
                if self.status.last_request_time
                else None
            ),
            "errors_count": len(self.status.errors),
            "api_configured": bool(self.config.api_key),
        }
