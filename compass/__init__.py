"""COMPASS: Bridging Agentic Reasoning and Dexterous Policies via Compiled Task Fields.

The package provides the run-time components of COMPASS. A task field is
compiled once per layout before execution; during execution a frozen
visuomotor policy proposes action chunks, and the field checks and, where
needed, corrects each chunk with zero VLM queries in the control loop.

Modules:
    potential: Closed-form stage potential V_z (Eq. 2) and its gradients.
    arbitration: Chunk test (Eq. 3), bounded descent correction (Eq. 4),
        detours, and policy workspace W_k handling (Algorithm 1).
    transitions: Three-valued transition predicates E_k and the stage machine.
    ledger: Stage ledger m and the non-target set N_z.
    runtime: Closed-loop runner connecting the field, the policy, and the robot.
    calibration: Board-free camera-to-robot calibration (Eq. 6).
    perception: Depth anchoring, mask lifting, and field overlay projection.
    geometry: SO(3) helpers and the end-effector-to-field frame transform.
    orientation: Parallel-jaw orientation goals from object geometry.
    replay: Offline replay of a recorded rollout through the field.
    run: Command-line entry point for compiled task fields.
"""
from compass.arbitration import (
    ActionChunk,
    ArbitrationConfig,
    ArmState,
    bounded_gradient_descent,
    decide,
    decide_bimanual,
    find_detour_goal,
    in_workspace,
    interpolate_chunk,
    is_admissible,
    repair_workspace_chunk,
    workspace_distance,
)
from compass.calibration import (
    CalibrationSample,
    calibrate_arm,
    leave_one_pose_out_cv,
    project_points,
)
from compass.geometry import (
    FrameTransform,
    geodesic_angle,
    integrate_so3,
    rotate_xy,
    slerp_quat,
    unit_quaternion,
)
from compass.ledger import TaskLedger
from compass.orientation import bind_geometry, geometry_spec, shape_axis
from compass.perception import (
    anchor_depth_to_plane,
    backproject_pixels,
    extract_xy_contour,
    lift_mask_to_3d,
    project_field_to_image,
)
from compass.potential import (
    evaluate,
    gripper_target,
    peak_coefficients,
    pose_terms,
    sdf_box,
    sdf_obstacle,
    sdf_polygon,
    support_radius,
    with_gripper_field,
    with_pose_field,
)
from compass.replay import (
    FakeReplayPolicy,
    OfflineRollout,
    ReplayFieldRunner,
    ReplayStepResult,
    RolloutStep,
)
from compass.runtime import (
    CompassRunner,
    OfflineMockEnv,
    OfflineMockPolicy,
    OfflineMockVisualChecker,
    PolicyClient,
    RobotEnv,
    RunReport,
    VisualChecker,
)
from compass.transitions import (
    PredicateStatus,
    StageMachine,
    StageObservation,
    StageSpec,
    appearance_check_predicate,
    build_predicate,
    enter_workspace_predicate,
    grasp_contact_predicate,
    release_in_region_predicate,
)

__all__ = [
    "ActionChunk",
    "ArbitrationConfig",
    "ArmState",
    "CalibrationSample",
    "CompassRunner",
    "FakeReplayPolicy",
    "FrameTransform",
    "OfflineMockEnv",
    "OfflineMockPolicy",
    "OfflineMockVisualChecker",
    "OfflineRollout",
    "PolicyClient",
    "PredicateStatus",
    "ReplayFieldRunner",
    "ReplayStepResult",
    "RobotEnv",
    "RolloutStep",
    "RunReport",
    "StageMachine",
    "StageObservation",
    "StageSpec",
    "TaskLedger",
    "VisualChecker",
    "anchor_depth_to_plane",
    "appearance_check_predicate",
    "backproject_pixels",
    "bind_geometry",
    "bounded_gradient_descent",
    "build_predicate",
    "calibrate_arm",
    "decide",
    "decide_bimanual",
    "enter_workspace_predicate",
    "evaluate",
    "extract_xy_contour",
    "find_detour_goal",
    "geodesic_angle",
    "geometry_spec",
    "grasp_contact_predicate",
    "gripper_target",
    "in_workspace",
    "integrate_so3",
    "interpolate_chunk",
    "is_admissible",
    "leave_one_pose_out_cv",
    "lift_mask_to_3d",
    "peak_coefficients",
    "pose_terms",
    "project_field_to_image",
    "project_points",
    "release_in_region_predicate",
    "repair_workspace_chunk",
    "rotate_xy",
    "sdf_box",
    "sdf_obstacle",
    "sdf_polygon",
    "shape_axis",
    "slerp_quat",
    "support_radius",
    "unit_quaternion",
    "with_gripper_field",
    "with_pose_field",
    "workspace_distance",
]
