from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from ..models import Aperture, Detector, LensStack, RayBundle, SimulationResult
from ..optics import apply_aperture, apply_lens, apply_thickness_error, drift
from ..sources import Source
from .diagnostics import envelope, focal_positions, focus
from .events import (
    APERTURE_PRIORITY,
    DETECTOR_PRIORITY,
    LENS_PRIORITY,
    THICKNESS_ERROR_PRIORITY,
    plan_events,
)
from .recorder import TrajectoryRecorder


@dataclass
class Simulator:
    energy_keV: float

    def __post_init__(self):
        if not np.isfinite(self.energy_keV) or self.energy_keV <= 0:
            raise ValueError("energy must be positive keV")

    def run(
        self,
        source: Source | RayBundle,
        stacks: Sequence[LensStack],
        detector: Detector,
        rays: int = 100000,
        seed: int | None = None,
        source_plane: float = 0.0,
        apertures: Sequence[Aperture] = (),
    ) -> SimulationResult:
        bundle = (
            source.sample(rays, seed) if isinstance(source, Source) else source.copy()
        )
        source_z = source.z if isinstance(source, Source) else source_plane
        initial = bundle.copy()
        acceptance_bundle = bundle.copy()
        initial_weight = float(np.sum(bundle.weight))
        events = plan_events(stacks, detector, apertures)
        constants = {
            index: stack.material.optical_constants(self.energy_keV)
            for index, stack in enumerate(stacks)
        }
        if events and events[0].z < source_z:
            raise ValueError("optical events cannot precede the source plane")
        recorder = TrajectoryRecorder(source_z, bundle)
        current_z = float(source_z)
        aperture_loss = 0.0
        absorption_loss = 0.0
        detector_bundle = None
        acceptance_detector_bundle = None
        detector_aperture_loss = 0.0
        detector_absorption_loss = 0.0
        for event in events:
            distance = event.z - current_z
            drift(bundle, distance)
            drift(acceptance_bundle, distance)
            current_z = event.z
            if event.priority == DETECTOR_PRIORITY:
                detector_bundle = bundle.copy()
                acceptance_detector_bundle = acceptance_bundle.copy()
                if detector.aperture is not None:
                    radial2 = np.sum(detector_bundle.position**2, axis=1)
                    rejected = detector_bundle.alive & (
                        radial2 > (detector.aperture * 0.5) ** 2
                    )
                    loss = float(np.sum(detector_bundle.weight[rejected]))
                    detector_bundle.alive[rejected] = False
                    detector_bundle.weight[rejected] = 0.0
                    acceptance_radial2 = np.sum(
                        acceptance_detector_bundle.position**2, axis=1
                    )
                    acceptance_rejected = acceptance_detector_bundle.alive & (
                        acceptance_radial2 > (detector.aperture * 0.5) ** 2
                    )
                    acceptance_detector_bundle.alive[acceptance_rejected] = False
                    acceptance_detector_bundle.weight[acceptance_rejected] = 0.0
                    detector_aperture_loss = aperture_loss + loss
                else:
                    detector_aperture_loss = aperture_loss
                detector_absorption_loss = absorption_loss
                snapshot = detector_bundle
                label = "detector"
            elif event.priority == LENS_PRIORITY:
                stack = stacks[event.element_index]
                optical = constants[event.element_index]
                lost_aperture, lost_absorption = apply_lens(
                    bundle,
                    stack,
                    optical.delta,
                    optical.mu,
                    event.surface_factor,
                )
                apply_lens(
                    acceptance_bundle,
                    stack,
                    optical.delta,
                    0.0,
                    event.surface_factor,
                )
                aperture_loss += lost_aperture
                absorption_loss += lost_absorption
                snapshot = bundle
                label = f"stack_{event.element_index}_lens_{event.lens_index}"
            elif event.priority == THICKNESS_ERROR_PRIORITY:
                stack = stacks[event.element_index]
                optical = constants[event.element_index]
                apply_thickness_error(bundle, stack, optical.delta)
                apply_thickness_error(acceptance_bundle, stack, optical.delta)
                snapshot = bundle
                label = f"stack_{event.element_index}_thickness_error"
            elif event.priority == APERTURE_PRIORITY:
                recorder.record(
                    event.z, bundle, f"aperture_{event.element_index}_before"
                )
                loss = apply_aperture(bundle, apertures[event.element_index])
                apply_aperture(acceptance_bundle, apertures[event.element_index])
                aperture_loss += loss
                snapshot = bundle
                label = f"aperture_{event.element_index}"
            recorder.record(event.z, snapshot, label)
            if event.priority == DETECTOR_PRIORITY:
                break
        trajectory = recorder.trajectory()
        if detector_bundle is None:
            raise RuntimeError("detector event was not evaluated")
        if acceptance_detector_bundle is None:
            raise RuntimeError("acceptance detector event was not evaluated")
        accepted_weight = float(np.sum(acceptance_detector_bundle.weight))
        detected_weight = float(np.sum(detector_bundle.weight))
        acceptance_fraction = (
            accepted_weight / initial_weight if initial_weight > 0 else np.nan
        )
        transmission_within_acceptance = (
            detected_weight / accepted_weight if accepted_weight > 0 else np.nan
        )
        return SimulationResult(
            initial,
            detector_bundle,
            detector.z,
            trajectory,
            envelope(trajectory),
            focus(detector_bundle, detector.z),
            initial_weight,
            detector_aperture_loss,
            detector_absorption_loss,
            {
                "energy_keV": self.energy_keV,
                "lens_stacks": len(stacks),
                "attenuation_model": "xraylib CS_Total_CP",
                "mu_total_m_inv": [constants[index].mu for index in range(len(stacks))],
                "focal_positions": focal_positions(trajectory),
                "thickness_errors": [
                    stack.thickness_error.metadata
                    if stack.thickness_error is not None
                    else None
                    for stack in stacks
                ],
                "acceptance_weight": accepted_weight,
                "acceptance_fraction": acceptance_fraction,
                "transmission_within_acceptance": transmission_within_acceptance,
            },
        )

    _envelope = staticmethod(envelope)
    _focus = staticmethod(focus)
    _focal_positions = staticmethod(focal_positions)


def simulate(
    source,
    stacks,
    detector,
    energy_keV,
    rays=100000,
    seed=None,
    source_plane=0.0,
    apertures=(),
):
    return Simulator(energy_keV).run(
        source, stacks, detector, rays, seed, source_plane, apertures
    )
