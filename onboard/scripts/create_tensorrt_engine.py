import os
from pathlib import Path

import tensorrt as trt
import torch
from modelopt.onnx.autocast import convert_to_mixed_precision
from onboard.inference.components.model import TriheadSegmentationModel


def set_training_mode(model: TriheadSegmentationModel, mode: bool = True):
    """Sets mode, but ensures backbone BatchNorms stay frozen."""
    model.train(mode)
    model.eval()
    model.yolo_backbone.eval()

    if hasattr(model, "yolo_backbone"):
        for m in model.yolo_backbone.modules():
            if isinstance(m, torch.nn.modules.batchnorm._BatchNorm):
                m.eval()

    return model


class ONNXParsingError(Exception):
    def __init__(self, *args):
        super().__init__(*args)


class TRTSerializedNetworkBuildingError(Exception):
    def __init__(self, *args):
        super().__init__(*args)


def convert_model_to_tensorrt():
    if not torch.cuda.is_available():
        raise SystemError("No CUDA NVIDIA GPU was found.")

    device = torch.device("cuda:0")
    torch.cuda.set_device(0)
    raw_model_weights_dir = Path("./../src/onboard/models/weights")
    trt_model_dir = Path("./../src/onboard/models/trt")
    onnx_model_dir = Path("./../src/onboard/models/onnx")

    os.makedirs(trt_model_dir, exist_ok=True)
    os.makedirs(onnx_model_dir, exist_ok=True)

    if not os.path.exists(onnx_model_dir / "lora_model_fp32.onnx"):
        lora_weights = torch.load(
            raw_model_weights_dir / "lora_model.pth",
            map_location=device,
            weights_only=True,
        )

        full_model = TriheadSegmentationModel(
            str(raw_model_weights_dir / "yolo26m-sem.pt"),
            device=device,
            include_depth=True,
            include_normals=True,
            slim=True,
        ).to(device=device)

        set_training_mode(full_model, False)

        full_model.load_state_dict(lora_weights)

        inputs_shape = (1, 3, 640, 640)
        dummy_input = torch.randn(inputs_shape).to(device=device)

        torch.onnx.export(
            full_model,
            dummy_input,
            onnx_model_dir / "lora_model_fp32.onnx",
            opset_version=18,
            input_names=["input"],
            output_names=["segmentation", "depth", "normals"],
        )

        model_fp16 = convert_to_mixed_precision(
            onnx_model_dir / "lora_model_fp32.onnx",
            "fp16",
            op_types_to_exclude=[
                # Normalization Layers
                "GroupNormalization",
                "LayerNormalization",
                "BatchNormalization",
                # Activation Layers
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

    trt_logger = trt.Logger(trt.Logger.WARNING)
    trt_builder = trt.Builder(trt_logger)
    trt_network = trt_builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.STRONGLY_TYPED)
    )

    config = trt_builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 30)

    onnx_parser = trt.OnnxParser(trt_network, trt_logger)
    success = onnx_parser.parse(model_fp16.SerializeToString())

    for idx in range(onnx_parser.num_errors):
        print(onnx_parser.get_error(idx))

    if not success:
        raise ONNXParsingError("Parsing Error.")

    serialized_engine = trt_builder.build_serialized_network(trt_network, config)

    if serialized_engine is None:
        raise TRTSerializedNetworkBuildingError("Engine Build Error.")

    with open(trt_model_dir / "model.engine", "wb") as f:
        f.write(serialized_engine)


if __name__ == "__main__":
    convert_model_to_tensorrt()
