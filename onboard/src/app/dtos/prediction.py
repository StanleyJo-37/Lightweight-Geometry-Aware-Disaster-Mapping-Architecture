import torch
from pydantic import BaseModel


class DPrediction(BaseModel):
    segmentation: torch.Tensor
    depth: torch.tensor
    surface_normal: torch.Tensor
