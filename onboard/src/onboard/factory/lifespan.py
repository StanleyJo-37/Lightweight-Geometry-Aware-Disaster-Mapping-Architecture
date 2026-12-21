import asyncio
from collections.abc import Callable
from contextlib import AsyncExitStack, asynccontextmanager
from typing import Any

from pydantic import BaseModel, ConfigDict

from onboard.factory.model import SegmentationModel

CallableFunc = Callable[..., Any]


class LifespanRegistry(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    model: SegmentationModel | None

    def get_empty_registry() -> "LifespanRegistry":
        return LifespanRegistry(model=None)


class LifespanManager:
    def __init__(self):
        self.lifespan_funcs: LifespanRegistry = LifespanRegistry.get_empty_registry()
        self.states: LifespanRegistry | None = LifespanRegistry.get_empty_registry()

    def register(self, name: "str", func: CallableFunc) -> None:
        key = name or func.__name__
        setattr(self.lifespan_funcs, key, func)

        return func

    @asynccontextmanager
    async def run(self):
        async with AsyncExitStack() as stack:
            self.states = LifespanRegistry.get_empty_registry()
            for key, factory in self.lifespan_funcs.model_dump().items():
                setattr(self.states, key, await stack.enter_async_context(factory()))

            try:
                yield self.states
            finally:
                self.states = LifespanRegistry.get_empty_registry()


def setup_lifespan_manager():
    lifespan_manager = LifespanManager()

    lifespan_manager.register("model", SegmentationModel)

    return lifespan_manager


if __name__ == "__main__":

    async def test():
        lifespan = setup_lifespan_manager()

        async with lifespan.run():
            lifespan.states.model.warmup()

    asyncio.run(test())
