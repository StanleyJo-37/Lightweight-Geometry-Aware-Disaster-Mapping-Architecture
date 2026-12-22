from typing import Annotated

from fastapi import Depends, Request

from .faults import arrival_time
from .settings import Settings, get_settings
from .storage import PackageStore
from .uploads import UploadStore


def get_package_store(request: Request, settings: Annotated[Settings, Depends(get_settings)]) -> PackageStore:
    return PackageStore(settings.storage.data_dir, request.app.state.locks)


def get_upload_store(
    request: Request, packages: Annotated[PackageStore, Depends(get_package_store)]
) -> UploadStore:
    return UploadStore(packages, request.app.state.locks)


# For route signatures: `packages: PackageStoreDep`.
PackageStoreDep = Annotated[PackageStore, Depends(get_package_store)]
UploadStoreDep = Annotated[UploadStore, Depends(get_upload_store)]
ArrivedAt = Annotated[str, Depends(arrival_time)]
