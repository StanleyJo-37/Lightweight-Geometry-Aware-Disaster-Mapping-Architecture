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

The drone expects the server on port 9000 (its default uplink URL is
`http://localhost:9000/uplink`):

```bash
uv run app
```

Settings come from `GS_*` environment variables, grouped with `__` (`GS_STORAGE__DATA_DIR`,
`GS_SERVER__PORT`, `GS_FAULTS__FAIL_EVERY`, ...; see `.env.example`). The old flat names
(`GS_DATA_DIR`, `GS_PORT`, ...) are refused at startup, with the new name in the message.

## Endpoints

| Method | Path | Description |
| ------ | ---- | ----------- |
| `GET`  | `/api/health` | Liveness check |
| `POST` | `/uplink/start` | Open or resume a chunked upload of one package; returns `{upload_id, received, complete}` |
| `PUT`  | `/uplink/{upload_id}?offset=N` | Append raw bytes at offset `N`; the last chunk returns the ack |
| `GET`  | `/uplink/{upload_id}` | How much of an upload has arrived |
| `POST` | `/uplink` | One-shot upload of a whole package (multipart) |

Packages are stored under `<GS_STORAGE__DATA_DIR>/<mission_id>/<frame_seq>_<quality>/`.
A frame keeps only its best quality; a worse package is acked but not stored.
Partial chunked uploads wait in `<GS_STORAGE__DATA_DIR>/.uploads/`.

Interactive docs: `http://127.0.0.1:8000/docs`
