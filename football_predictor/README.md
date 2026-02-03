# Sistema de Prediccion de Futbol Multivariable

Sistema de prediccion estadistica para partidos de futbol desarrollado como proyecto de tesis de grado.

## Descripcion

Este sistema implementa modelos estadisticos para predecir resultados de partidos de futbol, incluyendo:

1. **Modelo de Goles (Poisson Bivariado)**: Predice probabilidades 1X2, Over/Under, BTTS
2. **Modelo de Corners**: Predice total de corners con ajustes contextuales
3. **Modelo de Tarjetas (Booking Points)**: Predice nivel de fricccion del partido
4. **Modelo de Eficiencia Ofensiva**: Detecta equipos con suerte/mala suerte

## Estructura del Proyecto

```
football_predictor/
├── src/
│   ├── __init__.py
│   ├── api_client.py          # Cliente API-Football con cache
│   ├── synthetic_data.py      # Generador de datos sinteticos
│   ├── statistical_models.py  # Motor de prediccion (4 modelos)
│   ├── storage.py             # Sistema de almacenamiento CSV
│   ├── reporting.py           # Generador de reportes
│   └── utils.py               # Utilidades y constantes
├── data/
│   ├── raw/                   # Datos crudos de la API
│   ├── processed/             # Datos procesados
│   └── predictions/           # Predicciones generadas
├── tests/
│   └── test_models.py         # Tests unitarios
├── main.py                    # Orquestador principal
├── config.py                  # Configuracion
└── requirements.txt
```

## Instalacion

```bash
# Clonar repositorio
git clone <url-repositorio>
cd football_predictor

# Crear entorno virtual
python -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate   # Windows

# Instalar dependencias
pip install -r requirements.txt
```

## Configuracion

1. Registrarse en [API-Football](https://www.api-football.com/) (gratis, 100 req/dia)
2. Configurar API key:

```bash
export FOOTBALL_API_KEY="tu_api_key_aqui"
```

O modificar `config.py`:

```python
API_KEY = "tu_api_key_aqui"
```

## Uso

### Modo Basico

```bash
python main.py
```

### Con Argumentos

```bash
# Especificar equipos
python main.py --team1 "Leeds" --team2 "Sheffield United"

# Forzar datos sinteticos (sin API)
python main.py --synthetic

# Cambiar liga
python main.py --league premier_league

# Mostrar matriz de probabilidades
python main.py --matrix
```

### Programaticamente

```python
from src.api_client import DataExtractor
from src.statistical_models import StatisticalEngine
from src.synthetic_data import generate_synthetic_match_data

# Generar datos sinteticos
home_data = generate_synthetic_match_data(n_matches=5, team_strength="medium")
away_data = generate_synthetic_match_data(n_matches=5, team_strength="strong")

# Crear motor de prediccion
engine = StatisticalEngine(league_avg_goals=2.65)

# Generar prediccion
prediction = engine.predict_match_result(home_data, away_data)
print(f"Probabilidades: H:{prediction['prob_home']}% X:{prediction['prob_draw']}% A:{prediction['prob_away']}%")
```

## Tests

```bash
# Ejecutar todos los tests
pytest tests/ -v

# Con cobertura
pytest tests/ -v --cov=src
```

## Modelos Estadisticos

### 1. Modelo de Poisson

Los goles siguen una distribucion de Poisson porque son eventos discretos, raros e independientes.

**Formulas:**
- Fuerza de Ataque: `AS = Goles_marcados / Promedio_liga`
- Fuerza de Defensa: `DS = Goles_recibidos / Promedio_liga`
- Lambda local: `λ_home = liga_avg × AS_home × DS_away × ventaja_local`
- Lambda visitante: `λ_away = liga_avg × AS_away × DS_home`

**Referencias:**
- Maher, M.J. (1982). Modelling association football scores
- Dixon, M.J. & Coles, S.G. (1997). Modelling Association Football Scores

### 2. Modelo de Corners

Prediccion basada en promedios historicos con ajustes por:
- Favoritismo del equipo
- Posesion historica
- Regresion a la media

### 3. Modelo de Tarjetas (Booking Points)

Sistema de puntuacion:
- Tarjeta Amarilla = 10 puntos
- Tarjeta Roja = 25 puntos

Clasificacion:
- < 40 BP: Partido limpio
- 40-55 BP: Normal
- > 55 BP: Partido caliente

### 4. Modelo de Eficiencia

Detecta regresion estadistica analizando:
- Tasa de conversion (goles/tiros al arco)
- Precision de tiros
- Sobre/bajo rendimiento respecto a xG

## Partido de Ejemplo

```
Sunderland vs Burnley
Liga: EFL Championship
Fecha: 02/02/2026

Resultado mas probable: 1-1
Probabilidades: H:42.3% X:28.1% A:29.6%
Over 2.5: 48.5%
BTTS: 52.3%
```

## Licencia

Proyecto academico - Tesis de Grado

## Autor

Desarrollado como proyecto de tesis para demostracion de modelos estadisticos en deportes.
