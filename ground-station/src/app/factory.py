import logging

from fastapi import APIRouter, FastAPI
from fastapi.middleware.cors import CORSMiddleware

from .apis.health import api_router as health_router
from .apis.uplink import api_router as uplink_router
from .faults import FaultInjector
from .lifespan import lifespan
from .storage import Locks

logger = logging.getLogger()


def inject_router(app: FastAPI) -> None:
    api_router = APIRouter(prefix="/api")
    api_router.include_router(health_router)
    app.include_router(api_router)
    # The drone's contract is POST /uplink (spec §6), so no /api prefix.
    app.include_router(uplink_router)


def create_app() -> FastAPI:
    app = FastAPI(
        title="Ground Station API",
        version="0.1.0",
        debug=True,
        lifespan=lifespan,
        redirect_slashes=False,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:3000"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # State shared by the requests of this app (and not by other apps in the same process).
    app.state.locks = Locks()
    app.state.faults = FaultInjector()

    inject_router(app)

    return app
