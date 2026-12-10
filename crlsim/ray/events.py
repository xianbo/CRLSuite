from collections.abc import Sequence
from dataclasses import dataclass

from ..models import Aperture, Detector, LensStack

LENS_PRIORITY = 1.0
THICKNESS_ERROR_PRIORITY = 1.5
APERTURE_PRIORITY = 2.0
DETECTOR_PRIORITY = 3.0


@dataclass(frozen=True)
class RayEvent:
    z: float
    priority: float
    element_index: int
    lens_index: int = -1
    surface_factor: float = 0.0


def plan_events(
    stacks: Sequence[LensStack],
    detector: Detector,
    apertures: Sequence[Aperture] = (),
) -> list[RayEvent]:
    events = []
    for stack_index, stack in enumerate(stacks):
        for lens_index, z in enumerate(stack.centers):
            events.append(
                RayEvent(
                    float(z),
                    LENS_PRIORITY,
                    stack_index,
                    lens_index,
                    stack.surface_factor(lens_index),
                )
            )
        if stack.thickness_error is not None:
            events.append(
                RayEvent(
                    float(stack.z), THICKNESS_ERROR_PRIORITY, stack_index
                )
            )
    events.append(RayEvent(float(detector.z), DETECTOR_PRIORITY, -1))
    for aperture_index, aperture in enumerate(apertures):
        events.append(
            RayEvent(float(aperture.z), APERTURE_PRIORITY, aperture_index)
        )
    events.sort(key=lambda event: (event.z, event.priority))
    return events
