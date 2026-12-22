from datetime import datetime
from uuid import UUID

import torch
from pydantic import BaseModel


class DPredictionMeta(BaseModel):
    id: UUID
    inference_ms: float
    timestamp: datetime
    version: str


class DPrediction(BaseModel):
    segmentation: torch.Tensor
    depth: torch.tensor
    surface_normal: torch.Tensor


class DPredictionBatchMeta(BaseModel):
    batch_id: UUID
    inference_ms: float
    timestamp: datetime
    version: str


class DPredictionBatch(BaseModel):
    predictions: list[DPrediction]
    meta: DPredictionBatchMeta
    version: str
