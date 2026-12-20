from typing import Dict, Any
from collections.abc import Callable
from contextlib import AsyncExitStack, asynccontextmanager

from .model import create_model

CallableFunc = Callable[..., Any]
LifespanRegistry = Dict[str, CallableFunc]

class LifespanManager():
  lifespan_funcs: LifespanRegistry = {}
  states: LifespanRegistry = {}
  
  def __init__(self):
    pass
    
  def register(self, name: 'str', func: CallableFunc) -> None:
    key = name or func.__name__
    self.lifespan_funcs[key] = func
    
    return func
  
  @asynccontextmanager
  async def run(self):
    async with AsyncExitStack() as stack:
      self.states.clear()
      for key, factory in self.lifespan_funcs.items():
        self.states[key] = stack.enter_async_context(factory())
      
      try:
        yield self.states
      finally:
        self.states.clear()

def setup_manager():
  lifespan_manager = LifespanManager()
  
  lifespan_manager.register("model", create_model)
  
  return lifespan_manager