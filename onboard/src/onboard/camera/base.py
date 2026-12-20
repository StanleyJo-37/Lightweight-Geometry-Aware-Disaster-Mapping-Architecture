
from abc import ABC, abstractmethod
from typing import AsyncIterator
from onboard.src.onboard.camera.types import Frame

class Camera(ABC):
    @abstractmethod
    def frames(self) -> AsyncIterator[Frame]:
        "Iterate over the frames"
