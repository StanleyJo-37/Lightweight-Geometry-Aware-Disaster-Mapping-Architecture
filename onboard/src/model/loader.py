from types import SimpleNamespace

import torch
from peft import LoraConfig, get_peft_model

from .components.model import TriheadSegmentationModel
from .constants import NUM_CLASSES, TASK_CONFIG
from .types import DeviceType, AblationStudyType, ckpt


def load_model(
  model_type: AblationStudyType,
  device: DeviceType,
  training: bool
) -> TriheadSegmentationModel:
  def infuse_args(model: TriheadSegmentationModel) -> None:
    current_args = model.yolo_backbone.args if isinstance(model.yolo_backbone.args, dict) else {}
    current_args['nc'] = NUM_CLASSES
    model.yolo_backbone.args = SimpleNamespace(**current_args)

  def create_peft_model(model: TriheadSegmentationModel):
    testid_target_modules = []
    
    backbone_layers = list(model.yolo_backbone.model.children())[:11]
      
    for layer_idx, layer in enumerate(backbone_layers):
      for name, module in layer.named_modules():
        if isinstance(module, torch.nn.Conv2d) and module.groups == 1:
          full_name = f"model.{layer_idx}.{name}" if name else f"model.{layer_idx}"
          testid_target_modules.append(full_name)
    
    lora_config = LoraConfig(
      r=4,
      lora_alpha=8,
      lora_dropout=0.1,
      target_modules=testid_target_modules,
      bias="none",
    )

    peft_backbone = get_peft_model(model.yolo_backbone, peft_config=lora_config).to(device)

    for name, param in peft_backbone.named_parameters():
      if 'model.17' in name:
        param.requires_grad = True
    
    peft_backbone.print_trainable_parameters()
    peft_backbone.to(device)

    model.yolo_backbone = peft_backbone
    return model.to(device)
  
  include_depth, include_normals = TASK_CONFIG[model_type]
  
  model = TriheadSegmentationModel(
    yolo_pt_path='./weights/yolo26m-sem.pt',
    device=device,
    include_depth=include_depth,
    include_normals=include_normals
  )
  
  infuse_args(model)
  model = create_peft_model(model)
  
  state = torch.load(f'./weights/lora_weights/{model_type}.pth', map_location=device)
  model.load_state_dict(state, strict=True)
  
  if training:
    model.train(True)
    set_training_mode(model, True)
  else:
    model.train(False)
    model.eval()
    set_training_mode(model, False)
  
  return model

def set_training_mode(model: torch.nn.Module, mode: bool = True):
  """Sets mode, but ensures backbone BatchNorms stay frozen."""
  model.train(mode)
  
  if hasattr(model, 'yolo_backbone'):
    for m in model.yolo_backbone.modules():
      if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
        m.eval()
  
  return model
