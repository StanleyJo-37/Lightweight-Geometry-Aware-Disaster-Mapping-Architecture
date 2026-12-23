import torch


def depth_from_altitude(depth: torch.Tensor, alt_m: float) -> torch.Tensor:
    """Put the model's relative depth on the drone's altitude.

    The model was trained with a shift- and scale-invariant depth loss, so its
    values are only meaningful up to an offset and a scale. The camera looks
    straight down, so the typical (median) distance to what it sees is the
    height above ground, which telemetry gives. We shift the map so its median
    is that height and keep its own relief; the scale stays the model's (a
    single altitude cannot give both). Distances are never negative.
    """
    return (depth - depth.median() + alt_m).clamp(min=0.0)
