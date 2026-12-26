from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F

from app.inference.base import MODEL_SIZE, Inference, InferenceResult

# The engine's tensor names (scripts/create_tensorrt_engine.py exports them).
INPUT, SEG, DEPTH, NORMALS = "input", "segmentation", "depth", "normals"


class TensorRTInference(Inference):
    """The real model: the TensorRT engine built by scripts/create_tensorrt_engine.py.

    Needs an NVIDIA GPU, and an engine built on the same GPU and TensorRT
    version. Frames are scaled to 0..1 (the model was trained with no mean/std)
    and resized to 640 x 640 if they come in another size.
    """

    def __init__(self, engine_path: Path, device: str = "cuda:0", warmup: int = 3):
        import tensorrt as trt  # imported here so the fake backend runs without TensorRT

        if not torch.cuda.is_available():
            raise RuntimeError("the tensorrt inference backend needs an NVIDIA GPU, and none was found")
        if not engine_path.is_file():
            raise FileNotFoundError(
                f"no TensorRT engine at {engine_path} (build it: uv run --group build-model python scripts/create_tensorrt_engine.py)"
            )

        self._device = torch.device(device)
        torch.cuda.set_device(self._device)
        runtime = trt.Runtime(trt.Logger(trt.Logger.WARNING))
        engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
        if engine is None:
            raise RuntimeError(
                f"{engine_path} could not be loaded: it must be built on this GPU with this TensorRT version"
            )
        self._engine: Any = engine
        self._context: Any = engine.create_execution_context()

        dtypes = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16}
        # One buffer per tensor, allocated once and reused for every frame.
        self._buffers: dict[str, torch.Tensor] = {}
        for i in range(engine.num_io_tensors):
            name = engine.get_tensor_name(i)
            dtype = dtypes[engine.get_tensor_dtype(name)]
            shape = tuple(engine.get_tensor_shape(name))
            self._buffers[name] = torch.empty(shape, dtype=dtype, device=self._device)
            self._context.set_tensor_address(name, self._buffers[name].data_ptr())

        for _ in range(warmup):  # the first runs are slow (kernel selection, caches)
            self._run(torch.zeros(1, 3, MODEL_SIZE, MODEL_SIZE, device=self._device))

    def infer(self, image: torch.Tensor) -> InferenceResult:
        x = image.to(self._device, non_blocking=True).permute(2, 0, 1).unsqueeze(0).float() / 255.0
        if x.shape[-2:] != (MODEL_SIZE, MODEL_SIZE):
            x = F.interpolate(x, size=(MODEL_SIZE, MODEL_SIZE), mode="bilinear", align_corners=False)
        self._run(x)

        seg = self._buffers[SEG][0].argmax(dim=0).to(torch.uint8)  # (80, 80)
        depth = self._buffers[DEPTH][0, 0].float()  # (640, 640)
        normals = F.normalize(self._buffers[NORMALS][0].float(), dim=0).permute(1, 2, 0)  # (640, 640, 3)
        return InferenceResult(seg=seg.cpu(), depth=depth.cpu(), normals=normals.contiguous().cpu())

    def _run(self, x: torch.Tensor) -> None:
        self._buffers[INPUT].copy_(x.to(self._buffers[INPUT].dtype))
        stream = torch.cuda.current_stream(self._device)
        if not self._context.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        stream.synchronize()

