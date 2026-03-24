# Detección de Fraude en Transacciones Fintech

**Stack:** PostgreSQL · Python · Power BI

Proyecto de portafolio profesional que simula un sistema real de detección de fraude
para una empresa fintech. Demuestra SQL avanzado, análisis estadístico, scoring de riesgo
y modelos de machine learning no supervisados.

---

## Contexto del Problema

Las empresas fintech procesan millones de transacciones diarias. Sin un sistema de detección
temprana, el fraude puede consolidarse antes de ser detectado. Este proyecto simula la capa
analítica de un equipo de **Fraud & Risk Analytics**, implementando:

- Reglas de detección basadas en comportamiento transaccional
- Análisis estadístico (Z-score, IQR) para identificar outliers
- Score de riesgo ponderado por regla
- Modelos ML no supervisados: Isolation Forest y Local Outlier Factor

---

## Estructura del Proyecto

```
Analisis_De_Fraude/
├── main.py                     # Pipeline completo (un comando)
├── requirements.txt
├── .env                        # Credenciales DB (no commitear)
│
├── sql/
│   ├── 01_create_tables.sql    # Schema: users + transactions
│   ├── 02_indexes.sql          # Índices de performance
│   ├── 03_query_duplicates.sql # Regla 1: Pagos duplicados
│   ├── 04_query_velocity.sql   # Regla 2: Velocidad anómala
│   ├── 05_query_location_anomaly.sql # Regla 3: Imposibilidad geográfica
│   └── 06_query_amount_anomaly.sql  # Regla 4: Monto anómalo (3x avg)
│
├── src/
│   ├── config.py               # Constantes globales
│   ├── database.py             # DatabaseManager (PG + SQLite)
│   ├── generate_data.py        # Generación de 50k transacciones
│   ├── load_data.py            # Carga a PostgreSQL
│   ├── sql_analysis.py         # Ejecuta las 4 queries
│   ├── statistical_analysis.py # Z-score, IQR, risk score
│   ├── ml_models.py            # Isolation Forest + LOF
│   └── export_powerbi.py       # 4 CSVs para Power BI
│
├── data/raw/                   # Datos generados (CSV)
├── exports/                    # CSVs para Power BI
└── reports/                    # Gráficas PNG
```

---

## Configuración

### 1. Instalar dependencias

```bash
pip install -r requirements.txt
```

### 2. Configurar base de datos

**PostgreSQL** (recomendado):

```sql
-- En psql:
CREATE DATABASE fraud_detection;
CREATE USER fraud_user WITH ENCRYPTED PASSWORD 'tu_password';
GRANT ALL PRIVILEGES ON DATABASE fraud_detection TO fraud_user;
```

Editar `.env`:

```
DB_HOST=localhost
DB_PORT=5432
DB_NAME=fraud_detection
DB_USER=fraud_user
DB_PASSWORD=tu_password
USE_SQLITE_FALLBACK=false
```

**SQLite** (sin instalación):

```
USE_SQLITE_FALLBACK=true
```

### 3. Ejecutar el pipeline

```bash
python main.py
```

El pipeline completo toma aproximadamente 3–5 minutos.

---

## Metodología

### Reglas de Detección (SQL)

| Regla | Descripción | Peso en Score |
|-------|------------|---------------|
| Duplicate | Misma txn repetida en ≤30 segundos | 30 pts |
| Velocity | >5 transacciones en 60 segundos | 25 pts |
| Amount | Monto > 3x promedio histórico del usuario | 25 pts |
| Location | Ciudades distintas en ≤60 minutos | 20 pts |

### Risk Score

```
risk_score = rule_duplicate×30 + rule_velocity×25
           + rule_amount×25 + rule_location×20
```

| Rango  | Clasificación |
|--------|--------------|
| 0–25   | Low          |
| 26–44  | Medium       |
| 45–100 | High         |

### Análisis Estadístico

- **Z-Score por usuario**: detecta transacciones fuera de 3 desviaciones estándar del promedio propio del usuario
- **IQR global**: identifica outliers de monto a nivel de toda la cartera
- **Distribución de montos**: histograma log-scale + boxplot por status

### ML (Unsupervised)

- **Isolation Forest**: eficiente en datasets grandes, detecta puntos aislados en el espacio de features
- **Local Outlier Factor**: basado en densidad, detecta anomalías en regiones de alta concentración
- **Ensemble**: flaggeado si alguno de los dos modelos lo detecta

---

## Resultados Esperados

Con el dataset sintético de 50,000 transacciones:

| KPI | Valor aproximado |
|-----|----------------|
| % transacciones sospechosas | ~8–12% |
| Usuarios de riesgo alto | ~8% de 2,000 usuarios |
| Precisión Isolation Forest | ~0.45–0.65 |
| Recall Isolation Forest | ~0.30–0.55 |
| Precisión Ensemble | ~0.40–0.60 |

> Los valores varían porque los modelos ML son no supervisados — no conocen las etiquetas
> de fraude inyectadas. Un recall del 40–50% en detección no supervisada es considerado bueno.

---

## Dashboard Power BI

Importar los 4 archivos de `exports/` en Power BI Desktop:

| Página | Archivo fuente |
|--------|---------------|
| Overview Ejecutivo | `pbi_executive_overview.csv` |
| Detección de Anomalías | `pbi_anomaly_detection.csv` |
| Usuarios en Riesgo | `pbi_user_risk.csv` |
| Tendencias Temporales | `pbi_temporal_trends.csv` |

---

## Conclusiones Estratégicas (template para portafolio)

> El X% de las transacciones presenta comportamiento anómalo según las reglas de negocio definidas.
> El 70% del riesgo financiero se concentra en el 8% de los usuarios.
> Los modelos de detección no supervisada (Isolation Forest + LOF) identifican
> correctamente el ~45% del fraude inyectado sin etiquetas, con una tasa de
> falsos positivos del ~3%.

---

## Cómo presentarlo en tu CV

**Proyecto Destacado:**

> **Sistema de Detección de Fraude — Fintech Analytics** (PostgreSQL + Python + Power BI)
> - Diseño e implementación de 4 reglas de detección de fraude basadas en comportamiento transaccional
> - Análisis estadístico aplicado: Z-score por usuario, detección IQR, distribución de montos
> - Construcción de score de riesgo ponderado con clasificación Low/Medium/High
> - Modelos ML no supervisados: Isolation Forest y Local Outlier Factor (scikit-learn)
> - Dashboard ejecutivo de 4 páginas en Power BI con KPIs de negocio
> - Dataset sintético de 50,000 transacciones con fraude inyectado de forma controlada

---

*Proyecto de portafolio — Simulación con datos sintéticos.*
