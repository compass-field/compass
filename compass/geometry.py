"""SO(3) utilities and the calibrated end-effector-to-field frame transform.

All quaternions are in scalar-last ``[x, y, z, w]`` order, all angles are in
radians, and all positions are in metres.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np
from scipy.spatial.transform import Rotation


def unit_quaternion(value: object) -> np.ndarray:
    """Validate an xyzw quaternion and return it normalized.

    Raises:
        ValueError: If ``value`` is not a finite 4-vector or its norm differs
            from 1 by more than 0.01.
    """
    quat = np.asarray(value, dtype=float)
    if quat.shape != (4,) or not np.isfinite(quat).all():
        raise ValueError("Expected a finite (4,) xyzw quaternion")
    norm = float(np.linalg.norm(quat))
    if abs(norm - 1.0) > 0.01 or norm <= 1e-12:
        raise ValueError("Expected a unit xyzw quaternion")
    return quat / norm


def rotate_xy(vector: object, yaw: float) -> np.ndarray:
    """Rotate a 3D vector about the Z axis by ``yaw`` radians."""
    c, s = float(np.cos(yaw)), float(np.sin(yaw))
    x, y, z = np.asarray(vector, dtype=float)
    return np.array([c * x - s * y, s * x + c * y, z], dtype=float)


def integrate_so3(quat_xyzw: object, rotvec: object) -> np.ndarray:
    """Apply a left-multiplied SO(3) increment, returning ``exp([rotvec]_x) * R`` as xyzw.

    ``rotvec`` is expressed in the same (field) frame as ``R``, matching the
    rotation update of Paper Eq. 4.
    """
    rot = Rotation.from_rotvec(np.asarray(rotvec, dtype=float)) * Rotation.from_quat(unit_quaternion(quat_xyzw))
    return rot.as_quat()


def geodesic_angle(q1_xyzw: object, q2_xyzw: object) -> float:
    """Return the geodesic angle in radians between two unit xyzw quaternions."""
    r1 = Rotation.from_quat(unit_quaternion(q1_xyzw))
    r2 = Rotation.from_quat(unit_quaternion(q2_xyzw))
    return float((r1 * r2.inv()).magnitude())


def slerp_quat(q0_xyzw: object, q1_xyzw: object, t: float) -> np.ndarray:
    """Spherically interpolate between two unit xyzw quaternions along the shorter arc.

    Args:
        q0_xyzw: Start orientation.
        q1_xyzw: End orientation.
        t: Interpolation parameter; 0 returns ``q0`` and 1 returns ``q1``.

    Returns:
        The interpolated unit quaternion (xyzw).
    """
    q0 = unit_quaternion(q0_xyzw)
    q1 = unit_quaternion(q1_xyzw)
    dot = float(np.dot(q0, q1))
    # q and -q encode the same rotation; flip one so the interpolation takes the shorter arc.
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    # Nearly parallel quaternions: normalized linear interpolation avoids dividing by sin(theta) ~ 0.
    if dot > 0.9995:
        out = (1.0 - t) * q0 + t * q1
        return out / np.linalg.norm(out)
    theta_0 = np.arccos(np.clip(dot, -1.0, 1.0))
    theta = theta_0 * float(t)
    sin_0 = np.sin(theta_0)
    s0 = np.sin(theta_0 - theta) / sin_0
    s1 = np.sin(theta) / sin_0
    return s0 * q0 + s1 * q1


@dataclass(frozen=True)
class FrameTransform:
    """Map robot end-effector states to gripper-tip coordinates in the field frame (Paper Sec. 3.1).

    The field position of the gripper tip is
    ``p_t = scale * rotation @ (p_ee + R_ee @ tip_offset) + translation``.
    The default is the identity (zero tip offset, unit scale, aligned frames),
    in which case end-effector states are evaluated directly in the field frame.

    Attributes:
        rotation: Rotation from the arm base frame to the field frame, (3, 3).
        translation: Field-frame offset in metres, (3,).
        scale: Positive factor from base-frame to field-frame lengths.
        tip_offset: Gripper-tip offset in the end-effector frame in metres, (3,).
    """

    rotation: np.ndarray = field(default_factory=lambda: np.eye(3, dtype=float))
    translation: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=float))
    scale: float = 1.0
    tip_offset: np.ndarray = field(default_factory=lambda: np.zeros(3, dtype=float))

    def __post_init__(self) -> None:
        r = np.asarray(self.rotation, dtype=float).reshape(3, 3)
        t = np.asarray(self.translation, dtype=float).reshape(3)
        tip = np.asarray(self.tip_offset, dtype=float).reshape(3)
        s = float(self.scale)
        if not np.isfinite(s) or s <= 0.0:
            raise ValueError("FrameTransform scale must be finite and positive")
        if not np.isfinite(r).all() or not np.allclose(r.T @ r, np.eye(3), atol=1e-6) or not np.isclose(np.linalg.det(r), 1.0, atol=1e-6):
            raise ValueError("FrameTransform rotation must be proper orthonormal")
        if not np.isfinite(t).all() or not np.isfinite(tip).all():
            raise ValueError("FrameTransform translation and tip_offset must be finite")
        # The dataclass is frozen, so normalized arrays are stored through object.__setattr__.
        object.__setattr__(self, "rotation", r)
        object.__setattr__(self, "translation", t)
        object.__setattr__(self, "scale", s)
        object.__setattr__(self, "tip_offset", tip)

    @classmethod
    def from_dict(cls, data: dict | None) -> FrameTransform:
        """Construct a transform from a JSON-style dict; return the identity when ``data`` is empty or None."""
        if not data:
            return cls()
        return cls(
            rotation=data.get("rotation", np.eye(3)),
            translation=data.get("translation", np.zeros(3)),
            scale=float(data.get("scale", 1.0)),
            tip_offset=data.get("tip_offset", np.zeros(3)),
        )

    def is_identity(self) -> bool:
        """Return True if the transform is the identity with zero tip offset."""
        return (
            abs(self.scale - 1.0) <= 1e-12
            and np.allclose(self.rotation, np.eye(3), atol=1e-12)
            and np.allclose(self.translation, 0.0, atol=1e-12)
            and np.allclose(self.tip_offset, 0.0, atol=1e-12)
        )

    def to_field_position(self, ee_pos: object, ee_quat: object) -> np.ndarray:
        """Map an end-effector pose (p_ee, q_ee) to the gripper-tip position p_t in the field frame."""
        p = np.asarray(ee_pos, dtype=float).reshape(3)
        if np.allclose(self.tip_offset, 0.0):
            tip = p
        else:
            tip = p + Rotation.from_quat(unit_quaternion(ee_quat)).apply(self.tip_offset)
        return self.scale * (self.rotation @ tip) + self.translation

    def to_field_orientation(self, ee_quat: object) -> np.ndarray:
        """Map an end-effector orientation to the field frame (xyzw)."""
        rot = Rotation.from_matrix(self.rotation) * Rotation.from_quat(unit_quaternion(ee_quat))
        return rot.as_quat()

    def to_field_state(self, ee_pos: object, ee_quat: object, gripper: float) -> np.ndarray:
        """Return the 8D field-frame state ``[x, y, z, gripper, qx, qy, qz, qw]``."""
        return np.r_[self.to_field_position(ee_pos, ee_quat), float(gripper), self.to_field_orientation(ee_quat)]

    def pullback_gradients(
        self,
        field_grad_p: object,
        field_grad_r: object,
        ee_quat: object,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Pull field-frame gradients back to the end effector by the chain rule.

        Args:
            field_grad_p: Gradient of V_z with respect to the field-frame tip position, (3,).
            field_grad_r: Rotation gradient of V_z in the field frame, (3,).
            ee_quat: End-effector orientation (xyzw).

        Returns:
            A tuple ``(grad_p_ee, grad_R_ee)``. The rotation gradient includes
            the lever-arm term from the tip offset, since rotating the end
            effector also moves the tip.
        """
        gp = np.asarray(field_grad_p, dtype=float).reshape(3)
        gr = np.asarray(field_grad_r, dtype=float).reshape(3)
        ee_gp = self.scale * (self.rotation.T @ gp)
        tip_world = Rotation.from_quat(unit_quaternion(ee_quat)).apply(self.tip_offset)
        ee_gr = np.cross(tip_world, ee_gp) + (self.rotation.T @ gr)
        return ee_gp, ee_gr

    def field_shift_to_ee_shift(self, delta_field: object) -> np.ndarray:
        """Map a small field-frame position shift to the corresponding end-effector translation."""
        return (self.rotation.T @ np.asarray(delta_field, dtype=float).reshape(3)) / self.scale
