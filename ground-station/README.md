# Ground Station

FastAPI service for the disaster mapping system's ground station.

## Setup

```bash
uv sync
```

## Run

```bash
uv run fastapi dev src/app/main.py
```

Or:

```bash
uv run fastapi run src/app/main.py
```

## Endpoints

| Method | Path | Description |
| ------ | ---- | ----------- |
| `GET`  | `/api/health` | Liveness check |

Interactive docs: `http://127.0.0.1:8000/docs`
