from types import SimpleNamespace

import torch
from peft import LoraConfig, get_peft_model

from .components.model import TriheadSegmentationModel
from .constants import NUM_CLASSES, TASK_CONFIG
from .types import DeviceType, AblationStudyType, ckpt



def set_training_mode(model: torch.nn.Module, mode: bool = True):
  """Sets mode, but ensures backbone BatchNorms stay frozen."""
  model.train(mode)
  
  if hasattr(model, 'yolo_backbone'):
    for m in model.yolo_backbone.modules():
      if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
        m.eval()
  
  return model


def infuse_args(model: TriheadSegmentationModel) -> None:
  current_args = model.yolo_backbone.args if isinstance(model.yolo_backbone.args, dict) else {}
  current_args['nc'] = NUM_CLASSES
  model.yolo_backbone.args = SimpleNamespace(**current_args)

def load_model(
  model_type: AblationStudyType,
  device: DeviceType
) -> TriheadSegmentationModel:

  include_depth, include_normals = TASK_CONFIG[model_type]
  
  model = TriheadSegmentationModel(
    yolo_pt_path='./weights/yolo26m-sem.pt',
    device=device,
    include_depth=include_depth,
    include_normals=include_normals,
    slim=True
  )
  
  infuse_args(model)
  
  state = torch.load(f'./weights/lora_weights/{model_type}.pth', map_location=device)
  model.load_state_dict(state, strict=True)
  
  model.train(False)
  model.eval()
  set_training_mode(model, False)
  
  return model
