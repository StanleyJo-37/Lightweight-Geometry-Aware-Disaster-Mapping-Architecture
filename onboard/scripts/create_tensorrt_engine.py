"""Build the TensorRT engine from the trained weights.

    uv run --group build-model python scripts/create_tensorrt_engine.py [--weights model/weights/slim_model.pth] [--onnx-only]

The weights file decides the model: LoRA layers are merged if it still has them
(the full model, from 3_training.py), and the slim decoder heads are used if it
has those (from 6_capping.py, which merges LoRA first).

Needs an NVIDIA GPU for the engine, and the engine only runs on the GPU and
TensorRT version that built it. `--onnx-only` skips that step and runs anywhere.
Output: model/onnx/lora_model_fp32.onnx and model/trt/model.engine.
"""

import argparse
from pathlib import Path
from typing import Any, cast

import onnx
import tensorrt
import torch
from modelopt.onnx.autocast import convert_to_mixed_precision
from peft import LoraConfig, get_peft_model

from app.inference.components.model import TriheadSegmentationModel
from app.inference.components.SlimDecoderHead import SlimDecoderHead

# The tensorrt package ships no type information (its classes load at import time).
trt: Any = tensorrt

MODELS_DIR = Path(__file__).resolve().parents[1] / "model"
# The YOLO26 medium semantic-segmentation architecture, from ultralytics' own
# config. The checkpoint holds all the weights, so no pretrained .pt is needed.
DEFAULT_BACKBONE = "yolo26m-sem.yaml"
INPUT_SHAPE = (1, 3, 640, 640)


class ONNXParsingError(Exception):
    pass


class TRTSerializedNetworkBuildingError(Exception):
    pass


def wrap_backbone_with_lora(model: TriheadSegmentationModel) -> None:
    """The same LoRA setup as training (ai/training/3_training.py), so the
    checkpoint's keys match: rank 4 on every plain conv of the first 11 layers."""
    backbone = cast(torch.nn.Module, model.yolo_backbone)
    targets = []
    for idx, layer in enumerate(list(backbone.get_submodule("model").children())[:11]):
        for name, module in layer.named_modules():
            if isinstance(module, torch.nn.Conv2d) and module.groups == 1:
                targets.append(f"model.{idx}.{name}" if name else f"model.{idx}")
    config = LoraConfig(
        r=4, lora_alpha=8, lora_dropout=0.1, target_modules=targets, bias="none"
    )
    model.yolo_backbone = get_peft_model(cast(Any, backbone), peft_config=config)


def load_state(weights: Path) -> dict[str, torch.Tensor]:
    """The model's weights, from a plain state dict or a training checkpoint."""
    state = torch.load(weights, map_location="cpu", weights_only=True)
    return state["model"] if "model" in state else state


def load_merged_model(weights: Path, backbone: str, device: torch.device) -> TriheadSegmentationModel:
    state = load_state(weights)
    has_lora = any("lora_" in key for key in state)
    slim_head = SlimDecoderHead(out_channels=1).state_dict().keys()
    slim = {k.removeprefix("depth_head.") for k in state if k.startswith("depth_head.")} == slim_head
    print(f"{'slim' if slim else 'full'} model, LoRA {'to merge' if has_lora else 'already merged'}")

    model = TriheadSegmentationModel(
        backbone, device=str(device), include_depth=True, include_normals=True, slim=slim
    ).to(device)
    if has_lora:
        wrap_backbone_with_lora(model)
        model.to(device)
    model.load_state_dict(state, strict=True)
    if has_lora:
        model.merge_lora_model()  # LoRA layers folded into the plain convs
    return model.float().eval()


def export_onnx(model: TriheadSegmentationModel, path: Path, device: torch.device) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            model,
            (torch.randn(INPUT_SHAPE, device=device),),
            path,
            opset_version=18,
            input_names=["input"],
            output_names=["segmentation", "depth", "normals"],
        )


def to_mixed_precision(onnx_path: Path) -> onnx.ModelProto:
    return convert_to_mixed_precision(
        str(onnx_path),
        "fp16",
        op_types_to_exclude=[
            # Normalization layers
            "GroupNormalization",
            "LayerNormalization",
            "BatchNormalization",
            # Activation layers
            "Sigmoid",
            "Tanh",
            "Softmax",
            "Resize",
            "Mul",
            "Add",
            "ReduceMean",
            "Sub",
            "Pow",
            "Sqrt",
            "Div",
        ],
        nodes_to_exclude=[r".*\.head\..*"],
    )


def build_engine(model_fp16: onnx.ModelProto, engine_path: Path) -> None:
    if not torch.cuda.is_available():
        raise SystemError("TensorRT needs an NVIDIA GPU, and none was found.")

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    )
    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)

    parser = trt.OnnxParser(network, logger)
    ok = parser.parse(model_fp16.SerializeToString())
    for idx in range(parser.num_errors):
        print(parser.get_error(idx))
    if not ok:
        raise ONNXParsingError("Parsing Error.")

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise TRTSerializedNetworkBuildingError("Engine Build Error.")

    engine_path.parent.mkdir(parents=True, exist_ok=True)
    with open(engine_path, "wb") as f:
        f.write(serialized)


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--weights", type=Path, default=MODELS_DIR / "weights" / "lora_weights.pth")
    parser.add_argument("--backbone", default=DEFAULT_BACKBONE,
                        help="YOLO .yaml (architecture only) or .pt")
    parser.add_argument("--onnx-only", action="store_true",
                        help="stop after the fp16 ONNX, no TensorRT (works without a GPU)")
    args = parser.parse_args()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    onnx_path = MODELS_DIR / "onnx" / "lora_model_fp32.onnx"

    print(f"loading {args.weights} on {device}")
    model = load_merged_model(args.weights, args.backbone, device)
    print(f"exporting {onnx_path}")
    export_onnx(model, onnx_path, device)
    print("converting to fp16")
    model_fp16 = to_mixed_precision(onnx_path)

    if args.onnx_only:
        print("--onnx-only: skipping TensorRT")
        return
    engine_path = MODELS_DIR / "trt" / "model.engine"
    print(f"building {engine_path}")
    build_engine(model_fp16, engine_path)
    print("done")


if __name__ == "__main__":
    main()
