import logging
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Literal, Self

import tensorrt as trt
import torch
from cuda.bindings import runtime as cudart

from app.dtos.prediction import (
    DPrediction,
    DPredictionBatch,
    DPredictionBatchMeta,
    DPredictionMeta,
)

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

stream_handler = logging.StreamHandler()
formatter = logging.Formatter(
    fmt="%(asctime)s: %(message)s", datefmt="%Y-%m-%d %H:%M%S"
)
stream_handler.setFormatter(formatter)
logger.addHandler(stream_handler)


class WarmingUpError(Exception):
    def __init__(self, *args):
        super().__init__(*args)


class InputShapeError(Exception):
    def __init__(self, *args):
        super().__init__(*args)


class SegmentationModel:
    def __init__(
        self,
        device: str = torch.device("cuda"),
        engine_file_path: Path = Path("./src/app/models/trt/model.engine"),
        input_dtype: Literal["fp16", "fp32"] = "fp32",
        input_shape: tuple[int, int, int] = (3, 640, 640),
        batch_size: int = 1,
        warmup_after_build: bool = True,
    ):
        self.device = device
        self.engine_file_path = engine_file_path
        self.input_dtype = input_dtype
        self.input_shape = input_shape
        self.batch_size = batch_size
        self.version = "1.0.0"

        self.trt_logger = trt.Logger(trt.Logger.WARNING)

        self.trt_runtime = trt.Runtime(self.trt_logger)
        with open(self.engine_file_path, "rb") as f:
            self.trt_engine = self.trt_runtime.deserialize_cuda_engine(f.read())
            self.trt_context = self.trt_engine.create_execution_context()

        self.d_input = torch.randn(self.batch_size, *self.input_shape).to(
            device=self.device
        )
        self.seg_output_shape = self.trt_engine.get_tensor_shape("segmentation")
        self.d_output_seg = torch.randn((self.batch_size, *self.seg_output_shape)).to(
            device=self.device
        )
        self.depth_output_shape = self.trt_engine.get_tensor_shape("depth")
        self.d_output_dpt = torch.randn((self.batch_size, *self.depth_output_shape)).to(
            device=self.device
        )
        self.normal_output_shape = self.trt_engine.get_tensor_shape("normals")
        self.d_output_nrm = torch.randn(
            (self.batch_size, *self.normal_output_shape)
        ).to(device=self.device)
        self.d_outputs = [self.d_output_seg, self.d_output_dpt, self.d_output_nrm]

        self.tensor_names = [
            self.trt_engine.get_tensor_name(i)
            for i in range(self.trt_engine.num_io_tensors)
        ]

        self.input_name = next(
            n
            for n in self.tensor_names
            if self.trt_engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT
        )
        self.trt_context.set_tensor_address(self.input_name, self.d_input.data_ptr())

        self.trt_context.set_tensor_address(
            "segmentation", self.d_output_seg.data_ptr()
        )
        self.trt_context.set_tensor_address("depth", self.d_output_dpt.data_ptr())
        self.trt_context.set_tensor_address("normals", self.d_output_nrm.data_ptr())

        self.cuda_stream = torch.cuda.Stream(device=self.device)
        self.err, self.stream_ptr = cudart.cudaStreamCreate()

        self.warmed_up = False
        self.warming_up = False
        if warmup_after_build:
            self.warmup()

    def _predict_once(self, X: torch.Tensor) -> DPrediction:
        if not self.warmed_up and not self.warming_up:
            self.warmup()

        if X.shape != self.input_shape:
            raise InputShapeError

        self.d_input.copy_(X)

        now = datetime.now()

        start = time.perf_counter()
        self.trt_context.execute_async_v3(self.stream_ptr)
        self.cuda_stream.synchronize()
        end = time.perf_counter()

        return DPrediction(
            segmentation=self.d_output_seg.clone(),
            depth=self.d_output_dpt.clone(),
            surface_normal=self.d_output_nrm.clone(),
            meta=DPredictionMeta(
                id=uuid.uuid4(),
                timestamp=now,
                inference_ms=end - start,
                version=self.version,
            ),
        )

    def predict(self, X: torch.Tensor) -> DPredictionBatch:
        if not self.warmed_up and not self.warming_up:
            self.warmup()

        if X.shape == self.input_shape:
            now = datetime.now()

            start = time.perf_counter()
            prediction = self._predict_once(X)
            end = time.perf_counter()

            return DPredictionBatch(
                predictions=[prediction],
                meta=DPredictionBatchMeta(
                    batch_id=uuid.uuid4(),
                    timestamp=now,
                    inference_ms=end - start,
                    version=self.version,
                ),
            )

        X = X.contiguous()

        now = datetime.now()

        start = time.perf_counter()
        outs = [self._predict_once(x) for x in X]
        end = time.perf_counter()

        return DPredictionBatch(
            predictions=outs,
            meta=DPredictionBatchMeta(
                batch_id=uuid.uuid4(),
                timestamp=now,
                inference_ms=end - start,
                version=self.version,
            ),
        )

    def warmup(self):
        if self.warmed_up:
            logger.info("MODEL ALREDY WARMED UP")
            return
        logger.info("WARM UP STARTING")

        try:
            self.warming_up = True
            WARMUP_PREDS = 150
            for _ in range(WARMUP_PREDS):
                _ = self.predict(torch.randn(1, 3, 640, 640))
        except WarmingUpError:
            self.warming_up = False
            self.warmed_up = False
            return

        self.warming_up = False
        self.warmed_up = True
        logger.info("WARM UP COMPLETED")

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, exc_type, exc, tb):
        cudart.cudaStreamDestroy(self.stream_ptr)


if __name__ == "__main__":
    model = SegmentationModel()
