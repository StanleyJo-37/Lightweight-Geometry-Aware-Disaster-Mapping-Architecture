import uvicorn

from .factory import create_app

app = create_app()


def main() -> None:
    """Console script entry point (`uv run app`)."""
    uvicorn.run(app, host="0.0.0.0", port=9000)
