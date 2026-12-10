import numpy as np

from ..models import RayBundle, Trajectory


class TrajectoryRecorder:
    def __init__(self, source_z: float, bundle: RayBundle):
        self.z = [float(source_z)]
        self.position = [bundle.position.copy()]
        self.angle = [bundle.angle.copy()]
        self.weight = [bundle.weight.copy()]
        self.labels = ["source"]

    def record(self, z: float, bundle: RayBundle, label: str) -> None:
        self.z.append(z)
        self.position.append(bundle.position.copy())
        self.angle.append(bundle.angle.copy())
        self.weight.append(bundle.weight.copy())
        self.labels.append(label)

    def trajectory(self) -> Trajectory:
        return Trajectory(
            np.asarray(self.z),
            np.stack(self.position),
            np.stack(self.angle),
            np.stack(self.weight),
            tuple(self.labels),
        )
