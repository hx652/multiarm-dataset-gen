"""Pydantic v2 schemas and loaders for Recipe and Suite YAML files."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Annotated, Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

FloatRange = tuple[float, float]
Vec3 = tuple[float, float, float]
RgbaColor = tuple[float, float, float, float]


def _validate_finite_float(value: float, name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


def _validate_range(value: FloatRange, name: str, *, positive_min: bool = False) -> FloatRange:
    lo, hi = value
    _validate_finite_float(lo, f"{name}[0]")
    _validate_finite_float(hi, f"{name}[1]")
    if positive_min and lo <= 0.0:
        raise ValueError(f"{name}[0] must be > 0, got {lo!r}")
    if lo > hi:
        raise ValueError(f"{name} must satisfy min <= max, got ({lo!r}, {hi!r})")
    return value


def _validate_identifier(value: str, name: str) -> str:
    if not value:
        raise ValueError(f"{name} must be non-empty")
    if "__" in value or "/" in value or "\\" in value or "." in value:
        raise ValueError(
            f"{name} must not contain '__', '/', '\\\\', or '.', got {value!r}"
        )
    return value


def _validate_rgba(value: RgbaColor | None, name: str = "rgba") -> RgbaColor | None:
    if value is None:
        return None
    for idx, elem in enumerate(value):
        _validate_finite_float(elem, f"{name}[{idx}]")
        if elem < 0.0 or elem > 1.0:
            raise ValueError(f"{name}[{idx}] must be in [0, 1], got {elem!r}")
    return value


def _validate_vec3_finite(value: Vec3, name: str) -> Vec3:
    for idx, elem in enumerate(value):
        _validate_finite_float(elem, f"{name}[{idx}]")
    return value


class _StrictModel(BaseModel):
    """Base schema forbidding unknown fields to catch recipe/suite typos early."""

    model_config = ConfigDict(extra="forbid", frozen=True)


# ---------------------------------------------------------------------------
# Recipe sub-models
# ---------------------------------------------------------------------------


class ObjectPerturbationSpec(_StrictModel):
    """Per-object pose perturbation ranges for a scene object.

    Supports optional single-layer ``parent`` linkage ("parent moves, child follows").
    At generation time all perturbed poses are expanded into world-frame
    ``PoseOverrides.objects``.
    """

    parent: str | None = None
    dx_m: FloatRange = (0.0, 0.0)
    dy_m: FloatRange = (0.0, 0.0)
    dz_m: FloatRange = (0.0, 0.0)
    yaw_deg: FloatRange = (0.0, 0.0)

    @field_validator("dx_m", "dy_m", "dz_m", "yaw_deg")
    @classmethod
    def _check_ranges(cls, value: FloatRange, info) -> FloatRange:
        return _validate_range(value, str(info.field_name))


class ArmInitialQSpec(_StrictModel):
    """Per-arm nominal joint configuration and optional joint-space jitter."""

    nominal_rad: list[float] = Field(min_length=1)
    jitter_rad: float | list[float] | None = None

    @field_validator("nominal_rad")
    @classmethod
    def _check_nominal(cls, value: list[float]) -> list[float]:
        for idx, elem in enumerate(value):
            _validate_finite_float(elem, f"nominal_rad[{idx}]")
        return value

    @field_validator("jitter_rad")
    @classmethod
    def _check_jitter(cls, value: float | list[float] | None) -> float | list[float] | None:
        if value is None:
            return None
        if isinstance(value, list):
            if not value:
                raise ValueError("jitter_rad list must be non-empty")
            for idx, elem in enumerate(value):
                _validate_finite_float(elem, f"jitter_rad[{idx}]")
                if elem < 0.0:
                    raise ValueError(f"jitter_rad[{idx}] must be >= 0, got {elem!r}")
            return value
        _validate_finite_float(value, "jitter_rad")
        if value < 0.0:
            raise ValueError(f"jitter_rad must be >= 0, got {value!r}")
        return value

    @model_validator(mode="after")
    def _check_jitter_len(self) -> ArmInitialQSpec:
        if isinstance(self.jitter_rad, list) and len(self.jitter_rad) != len(self.nominal_rad):
            raise ValueError(
                f"jitter_rad length ({len(self.jitter_rad)}) must match "
                f"nominal_rad length ({len(self.nominal_rad)})"
            )
        return self


class RobotInitialQSpec(_StrictModel):
    """Per-``robot_id`` shared nominal configuration and/or joint-space jitter.

    Allows ``ur7e`` and ``native`` tracks to share the same scene recipe.
    """

    nominal_rad: list[float] | None = None
    jitter_rad: float | list[float] = 0.0

    @field_validator("nominal_rad")
    @classmethod
    def _check_nominal(cls, value: list[float] | None) -> list[float] | None:
        if value is None:
            return None
        if not value:
            raise ValueError("nominal_rad must be non-empty when provided")
        for idx, elem in enumerate(value):
            _validate_finite_float(elem, f"nominal_rad[{idx}]")
        return value

    @field_validator("jitter_rad")
    @classmethod
    def _check_jitter(cls, value: float | list[float]) -> float | list[float]:
        if isinstance(value, list):
            if not value:
                raise ValueError("jitter_rad list must be non-empty")
            for idx, elem in enumerate(value):
                _validate_finite_float(elem, f"jitter_rad[{idx}]")
                if elem < 0.0:
                    raise ValueError(f"jitter_rad[{idx}] must be >= 0, got {elem!r}")
            return value
        _validate_finite_float(value, "jitter_rad")
        if value < 0.0:
            raise ValueError(f"jitter_rad must be >= 0, got {value!r}")
        return value

    @model_validator(mode="after")
    def _check_lengths(self) -> RobotInitialQSpec:
        if (
            self.nominal_rad is not None
            and isinstance(self.jitter_rad, list)
            and len(self.jitter_rad) != len(self.nominal_rad)
        ):
            raise ValueError(
                f"jitter_rad length ({len(self.jitter_rad)}) must match "
                f"nominal_rad length ({len(self.nominal_rad)})"
            )
        return self


class ArmLinkEndpointSpec(_StrictModel):
    """Endpoint referencing a specific link of an arm (maps to ``mw.ArmLinkRef``)."""

    arm: str = Field(min_length=1)
    link: str = Field(min_length=1)


class ObjectEndpointSpec(_StrictModel):
    """Endpoint referencing an environment object (maps to ``mw.ObjectRef``)."""

    object: str = Field(min_length=1)


CollisionEndpointSpec = ArmLinkEndpointSpec | ObjectEndpointSpec


class ClearanceOverrideSpec(_StrictModel):
    """Symmetric per-pair clearance margin override (maps to ``mw.ClearanceOverride``)."""

    a: CollisionEndpointSpec
    b: CollisionEndpointSpec
    margin_m: float = Field(ge=0.0)

    @field_validator("margin_m")
    @classmethod
    def _check_margin(cls, value: float) -> float:
        return _validate_finite_float(value, "margin_m")


class ClearanceConfig(_StrictModel):
    """Safety clearance margins for joint ``initial_q`` validation.

    Maps directly to ``multiarm_world.ClearancePolicy(default_margin_m=...,
    self_margin_m=..., environment_margin_m=..., inter_arm_margin_m=..., overrides=...)``.
    """

    default_margin_m: float = Field(default=0.01, ge=0.0)
    self_margin_m: float | None = Field(default=None, ge=0.0)
    environment_margin_m: float | None = Field(default=None, ge=0.0)
    inter_arm_margin_m: float | None = Field(default=None, ge=0.0)
    overrides: list[ClearanceOverrideSpec] = Field(default_factory=list)

    @field_validator(
        "default_margin_m", "self_margin_m", "environment_margin_m", "inter_arm_margin_m"
    )
    @classmethod
    def _check_margins(cls, value: float | None, info) -> float | None:
        if value is not None:
            _validate_finite_float(value, str(info.field_name))
        return value


class InitialQConfig(_StrictModel):
    """Joint initial configuration spec for all arms in a scene.

    Lookup order at generation time:
      1. ``by_arm[arm_id]`` (nominal and optional jitter)
      2. Fallback to ``by_robot[robot_id]`` for any arm not in ``by_arm`` or
         whose ``jitter_rad`` is ``None``.
    """

    by_arm: dict[str, ArmInitialQSpec] = Field(default_factory=dict)
    by_robot: dict[str, RobotInitialQSpec] = Field(default_factory=dict)
    clearance: ClearanceConfig = Field(default_factory=ClearanceConfig)

    @model_validator(mode="after")
    def _require_any_source(self) -> InitialQConfig:
        if not self.by_arm and not self.by_robot:
            raise ValueError("initial_q must specify at least one entry in by_arm or by_robot")
        return self


class ObstaclePlacementSpec(_StrictModel):
    """Surface placement region for randomly generated ``extra_obstacles``.

    v1 restricts ``anchor`` to ``"bottom"`` so the generator shifts obstacle center
    Z by ``+height / 2`` above ``surface_z_m`` in the ``parent`` frame.
    """

    parent: str = Field(default="world", min_length=1)
    x_range_m: FloatRange
    y_range_m: FloatRange
    surface_z_m: float
    anchor: Literal["bottom"] = "bottom"
    yaw_deg_range: FloatRange = (-180.0, 180.0)

    @field_validator("x_range_m", "y_range_m", "yaw_deg_range")
    @classmethod
    def _check_ranges(cls, value: FloatRange, info) -> FloatRange:
        return _validate_range(value, str(info.field_name))

    @field_validator("surface_z_m")
    @classmethod
    def _check_surface_z(cls, value: float) -> float:
        return _validate_finite_float(value, "surface_z_m")


class BoxObstacleTemplate(_StrictModel):
    """Box obstacle template for ``extra_obstacles``."""

    name: str = Field(min_length=1)
    shape: Literal["box"] = "box"
    weight: float = Field(default=1.0, gt=0.0)
    size_x_range_m: FloatRange
    size_y_range_m: FloatRange
    size_z_range_m: FloatRange
    rgba: RgbaColor | None = None

    @field_validator("weight")
    @classmethod
    def _check_weight(cls, value: float) -> float:
        return _validate_finite_float(value, "weight")

    @field_validator("rgba")
    @classmethod
    def _check_rgba(cls, value: RgbaColor | None) -> RgbaColor | None:
        return _validate_rgba(value, "rgba")

    @field_validator("size_x_range_m", "size_y_range_m", "size_z_range_m")
    @classmethod
    def _check_sizes(cls, value: FloatRange, info) -> FloatRange:
        return _validate_range(value, str(info.field_name), positive_min=True)


class CylinderObstacleTemplate(_StrictModel):
    """Cylinder obstacle template for ``extra_obstacles``."""

    name: str = Field(min_length=1)
    shape: Literal["cylinder"] = "cylinder"
    weight: float = Field(default=1.0, gt=0.0)
    radius_range_m: FloatRange
    length_range_m: FloatRange
    rgba: RgbaColor | None = None

    @field_validator("weight")
    @classmethod
    def _check_weight(cls, value: float) -> float:
        return _validate_finite_float(value, "weight")

    @field_validator("rgba")
    @classmethod
    def _check_rgba(cls, value: RgbaColor | None) -> RgbaColor | None:
        return _validate_rgba(value, "rgba")

    @field_validator("radius_range_m", "length_range_m")
    @classmethod
    def _check_sizes(cls, value: FloatRange, info) -> FloatRange:
        return _validate_range(value, str(info.field_name), positive_min=True)


ObstacleTemplateSpec = Annotated[
    BoxObstacleTemplate | CylinderObstacleTemplate,
    Field(discriminator="shape"),
]


class ExtraObstaclesConfig(_StrictModel):
    """Extra static obstacles sampled per scene.

    Obstacle count ``k`` (drawn from inclusive ``count_range``), template types,
    and dimensions are locked at the Sample level across world retries.
    """

    count_range: tuple[int, int] = (0, 0)
    placement: ObstaclePlacementSpec | None = None
    templates: list[ObstacleTemplateSpec] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_consistency(self) -> ExtraObstaclesConfig:
        k_min, k_max = self.count_range
        if k_min < 0 or k_min > k_max:
            raise ValueError(
                f"count_range must satisfy 0 <= k_min <= k_max, got {self.count_range!r}"
            )
        names = [t.name for t in self.templates]
        if len(names) != len(set(names)):
            raise ValueError("extra_obstacles.templates names must be unique")
        if k_max > 0:
            if self.placement is None:
                raise ValueError("extra_obstacles.placement is required when count_range[1] > 0")
            if not self.templates:
                raise ValueError(
                    "extra_obstacles.templates must be non-empty when count_range[1] > 0"
                )
        return self


class RegionSpec(_StrictModel):
    """Axis-aligned 6D goal sampling region relative to ``parent``.

    Supports zero-thickness planar/line regions (``box_min_m[i] == box_max_m[i]``).
    Orientation is sampled in the tool's own ``+Z`` frame: uniform yaw in
    ``yaw_deg_range`` and spherical-cap uniform tilt in ``[0, tilt_max_deg]``.
    """

    parent: str = Field(default="world", min_length=1)
    box_min_m: Vec3
    box_max_m: Vec3
    nominal_rpy_deg: Vec3 = (0.0, 0.0, 0.0)
    yaw_deg_range: FloatRange = (-180.0, 180.0)
    tilt_max_deg: float = Field(default=0.0, ge=0.0, le=180.0)

    @field_validator("box_min_m", "box_max_m", "nominal_rpy_deg")
    @classmethod
    def _check_vec3(cls, value: Vec3, info) -> Vec3:
        return _validate_vec3_finite(value, str(info.field_name))

    @field_validator("yaw_deg_range")
    @classmethod
    def _check_yaw(cls, value: FloatRange) -> FloatRange:
        return _validate_range(value, "yaw_deg_range")

    @field_validator("tilt_max_deg")
    @classmethod
    def _check_tilt(cls, value: float) -> float:
        return _validate_finite_float(value, "tilt_max_deg")

    @model_validator(mode="after")
    def _check_box_bounds(self) -> RegionSpec:
        for axis, (lo, hi) in enumerate(zip(self.box_min_m, self.box_max_m, strict=True)):
            if lo > hi:
                raise ValueError(
                    f"box_min_m[{axis}] ({lo!r}) must be <= box_max_m[{axis}] ({hi!r})"
                )
        return self


class WeightedRegionRef(_StrictModel):
    """Reference to a named ``RegionSpec`` with positive sampling weight."""

    region_id: str = Field(min_length=1)
    weight: float = Field(default=1.0, gt=0.0)

    @field_validator("weight")
    @classmethod
    def _check_weight(cls, value: float) -> float:
        return _validate_finite_float(value, "weight")


class PoolRandomTaskSpec(_StrictModel):
    """Randomly draw each goal's region from ``pool``.

    ``avoid_consecutive_same=True`` is only permitted when ``len(pool) >= 2`` and
    all regions in ``pool`` have equal weight (preventing marginal distortion).
    """

    mode: Literal["pool_random"] = "pool_random"
    pool: list[WeightedRegionRef] = Field(min_length=1)
    avoid_consecutive_same: bool = False

    @model_validator(mode="after")
    def _validate_pool(self) -> PoolRandomTaskSpec:
        ids = [item.region_id for item in self.pool]
        if len(ids) != len(set(ids)):
            raise ValueError("pool_random.pool must not contain duplicate region_id entries")
        if self.avoid_consecutive_same:
            if len(self.pool) < 2:
                raise ValueError("avoid_consecutive_same=True requires at least 2 distinct regions")
            first_weight = self.pool[0].weight
            if not all(
                math.isclose(item.weight, first_weight, rel_tol=1e-9, abs_tol=0.0)
                for item in self.pool[1:]
            ):
                raise ValueError(
                    "avoid_consecutive_same=True is only allowed when all region weights are equal"
                )
        return self


class AlternatingTaskSpec(_StrictModel):
    """Alternate between ``pool_a`` and ``pool_b`` with a 50/50 per-arm start phase."""

    mode: Literal["alternating"] = "alternating"
    pool_a: list[WeightedRegionRef] = Field(min_length=1)
    pool_b: list[WeightedRegionRef] = Field(min_length=1)

    @model_validator(mode="after")
    def _validate_pools(self) -> AlternatingTaskSpec:
        for field_name, pool in (("pool_a", self.pool_a), ("pool_b", self.pool_b)):
            ids = [item.region_id for item in pool]
            if len(ids) != len(set(ids)):
                raise ValueError(
                    f"alternating.{field_name} must not contain duplicate region_id entries"
                )
        return self


ArmTaskSpec = Annotated[
    PoolRandomTaskSpec | AlternatingTaskSpec,
    Field(discriminator="mode"),
]


class Recipe(_StrictModel):
    """Per-scene workstation recipe (layer 1: scene layout and sampling geometry only).

    Intentionally excludes ``num_goals``, ``split``, and ``seed``; those belong
    strictly to ``Suite``.
    """

    recipe_version: Literal["1.0"] = "1.0"
    scene_id: str = Field(min_length=1)
    scene: str = Field(min_length=1)
    object_perturbations: dict[str, ObjectPerturbationSpec] = Field(default_factory=dict)
    initial_q: InitialQConfig
    extra_obstacles: ExtraObstaclesConfig = Field(default_factory=ExtraObstaclesConfig)
    regions: dict[str, RegionSpec] = Field(min_length=1)
    arm_tasks: dict[str, ArmTaskSpec] = Field(min_length=1)

    @field_validator("scene_id")
    @classmethod
    def _check_scene_id(cls, value: str) -> str:
        return _validate_identifier(value, "scene_id")

    @model_validator(mode="after")
    def _validate_cross_references(self) -> Recipe:
        # 1. Validate single-layer parent constraint on object_perturbations.
        for obj_id, spec in self.object_perturbations.items():
            if spec.parent is None:
                continue
            if spec.parent == obj_id:
                raise ValueError(
                    f"object_perturbations[{obj_id!r}].parent cannot reference itself"
                )
            parent_spec = self.object_perturbations.get(spec.parent)
            if parent_spec is not None and parent_spec.parent is not None:
                raise ValueError(
                    f"object_perturbations[{obj_id!r}] exceeds single-layer parent depth "
                    f"(parent {spec.parent!r} already has parent {parent_spec.parent!r})"
                )

        # 2. Validate every region_id referenced in arm_tasks exists in regions.
        for arm_id, task in self.arm_tasks.items():
            if isinstance(task, PoolRandomTaskSpec):
                refs = task.pool
            else:
                refs = [*task.pool_a, *task.pool_b]
            for ref in refs:
                if ref.region_id not in self.regions:
                    raise ValueError(
                        f"arm_tasks[{arm_id!r}] references unknown region_id {ref.region_id!r}"
                    )
        return self


# ---------------------------------------------------------------------------
# Suite sub-models
# ---------------------------------------------------------------------------


class ProblemRulesSpec(_StrictModel):
    """Suite-level default task rules (degrees converted to radians for ``mw.ProblemRules``)."""

    position_tolerance_m: float = Field(default=0.005, gt=0.0)
    orientation_tolerance_deg: float = Field(default=5.0, gt=0.0)
    must_stop: bool = False
    return_home: bool = True
    home_joint_tolerance_deg: float | None = Field(default=2.0, gt=0.0)
    home_joint_tolerance_m: float | None = Field(default=None, gt=0.0)

    @field_validator(
        "position_tolerance_m",
        "orientation_tolerance_deg",
        "home_joint_tolerance_deg",
        "home_joint_tolerance_m",
    )
    @classmethod
    def _check_finite(cls, value: float | None, info) -> float | None:
        if value is not None:
            _validate_finite_float(value, str(info.field_name))
        return value


class SamplingBudgets(_StrictModel):
    """Retry budgets and numerical tolerances for the 4-layer sampling loop."""

    max_world_attempts: int = Field(default=20, ge=1)
    max_initial_q_retries: int = Field(default=100, ge=1)
    max_obstacle_placement_retries: int = Field(default=50, ge=1)
    max_goal_retries: int = Field(default=100, ge=1)
    dls_ik_seeds: int = Field(default=16, ge=1)
    dls_ik_max_iterations: int = Field(default=200, ge=1)
    fixed_penetration_tolerance_m: float = Field(default=1e-4, ge=0.0)

    @field_validator("fixed_penetration_tolerance_m")
    @classmethod
    def _check_tol(cls, value: float) -> float:
        return _validate_finite_float(value, "fixed_penetration_tolerance_m")


class Suite(_StrictModel):
    """Dataset suite manifest (layer 2: seeds, tiers, splits, budgets, and recipe list)."""

    suite_version: Literal["1.0"] = "1.0"
    suite_name: str = Field(min_length=1)
    robot_track: str = Field(min_length=1)
    master_seed: int = Field(ge=0)
    default_rules: ProblemRulesSpec = Field(default_factory=ProblemRulesSpec)
    tiers: dict[str, int] = Field(min_length=1)
    splits: dict[str, int] = Field(min_length=1)
    budgets: SamplingBudgets = Field(default_factory=SamplingBudgets)
    recipes: list[str] = Field(min_length=1)

    @field_validator("tiers")
    @classmethod
    def _check_tiers(cls, value: dict[str, int]) -> dict[str, int]:
        for tier_name, num_goals in value.items():
            _validate_identifier(tier_name, "tier")
            if num_goals < 1:
                raise ValueError(f"tiers[{tier_name!r}] must be >= 1, got {num_goals!r}")
        return value

    @field_validator("splits")
    @classmethod
    def _check_splits(cls, value: dict[str, int]) -> dict[str, int]:
        for split_name, count in value.items():
            _validate_identifier(split_name, "split")
            if count < 1:
                raise ValueError(f"splits[{split_name!r}] must be >= 1, got {count!r}")
        return value


# ---------------------------------------------------------------------------
# Public loaders
# ---------------------------------------------------------------------------


class _StrictSafeLoader(yaml.SafeLoader):
    """YAML SafeLoader that rejects duplicate keys within any mapping."""


def _construct_unique_mapping(
    loader: _StrictSafeLoader, node: yaml.MappingNode, deep: bool = False
) -> dict[Any, Any]:
    mapping: dict[Any, Any] = {}
    for key_node, value_node in node.value:
        key = loader.construct_object(key_node, deep=deep)
        try:
            exists = key in mapping
        except TypeError as exc:
            raise ValueError(f"Unhashable YAML mapping key: {key!r}") from exc
        if exists:
            raise ValueError(f"Duplicate YAML key: {key!r}")
        mapping[key] = loader.construct_object(value_node, deep=deep)
    return mapping


_StrictSafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_unique_mapping,
)


def _load_yaml_mapping_with_text(path: Path | str) -> tuple[Path, dict[str, Any], str]:
    resolved_path = Path(path).resolve()
    raw = resolved_path.read_text(encoding="utf-8")
    try:
        data = yaml.load(raw, Loader=_StrictSafeLoader)
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML syntax in {resolved_path}: {exc}") from exc
    if not isinstance(data, dict):
        raise ValueError(
            f"Top-level YAML value in {resolved_path} must be a mapping, got {type(data).__name__}"
        )
    return resolved_path, data, raw


def _resolve_relative_path(raw_path: str, base_dir: Path) -> str:
    candidate = Path(raw_path)
    if not candidate.is_absolute():
        candidate = base_dir / candidate
    return str(candidate.resolve())


def load_recipe_with_text(path: Path | str) -> tuple[Recipe, str]:
    """Load and validate a ``Recipe`` YAML file, returning ``(recipe, raw_text)``.

    职责：
      单次读取配方 YAML 原文，使用同一份文本完成重复键校验与 Pydantic 模型验证，
      并将相对 ``scene`` 路径按配方文件所在目录解析为规范化绝对路径字符串；
      同时返回未改动的原始文本，供调用方归档到 ``provenance/``，避免二次读取导致
      “解析内容与归档快照不一致”。

    输入要求：
      - ``path`` 指向存在的 UTF-8 YAML 文件，顶层必须为映射（mapping）。

    边界情况与失败方式：
      - 文件不存在或不可读时抛出 ``FileNotFoundError`` / ``OSError``。
      - YAML 语法错误、存在重复键或顶层非映射时抛出 ``ValueError``。
      - 任何字段类型、取值范围或跨字段校验失败时抛出 ``pydantic.ValidationError``。
    """
    resolved_path, data, raw_text = _load_yaml_mapping_with_text(path)
    recipe = Recipe.model_validate(data)
    scene_abs = _resolve_relative_path(recipe.scene, resolved_path.parent)
    return recipe.model_copy(update={"scene": scene_abs}), raw_text


def load_recipe(path: Path | str) -> Recipe:
    """Load and validate a ``Recipe`` YAML file from disk.

    职责：
      读取单份场景配方 YAML，校验重复键与全部 Pydantic 模型约束，并将相对
      ``scene`` 路径按配方文件所在目录解析为规范化绝对路径字符串。

    输入要求：
      - ``path`` 指向存在的 UTF-8 YAML 文件，顶层必须为映射（mapping）。

    边界情况与失败方式：
      - 文件不存在或不可读时抛出 ``FileNotFoundError`` / ``OSError``。
      - YAML 语法错误、存在重复键或顶层非映射时抛出 ``ValueError``。
      - 任何字段类型、取值范围或跨字段校验失败（如非等权 ``avoid_consecutive_same``、
        不支持的障碍形状或非 ``bottom`` 锚点）时抛出 ``pydantic.ValidationError``。
    """
    recipe, _raw_text = load_recipe_with_text(path)
    return recipe


def load_suite_with_text(path: Path | str) -> tuple[Suite, str]:
    """Load and validate a ``Suite`` YAML file, returning ``(suite, raw_text)``.

    职责：
      单次读取发卷清单 YAML 原文，使用同一份文本完成重复键校验与 Pydantic 模型验证，
      并将 ``recipes`` 列表中的相对路径按清单文件所在目录解析为规范化绝对路径字符串；
      同时返回未改动的原始文本，供调用方归档到 ``provenance/``，避免二次读取导致
      “解析内容与归档快照不一致”。

    输入要求：
      - ``path`` 指向存在的 UTF-8 YAML 文件，顶层必须为映射（mapping）。

    边界情况与失败方式：
      - 文件不存在或不可读时抛出 ``FileNotFoundError`` / ``OSError``。
      - YAML 语法错误、存在重复键或顶层非映射时抛出 ``ValueError``。
      - 任何字段校验失败时抛出 ``pydantic.ValidationError``。
    """
    resolved_path, data, raw_text = _load_yaml_mapping_with_text(path)
    suite = Suite.model_validate(data)
    resolved_recipes = [
        _resolve_relative_path(item, resolved_path.parent) for item in suite.recipes
    ]
    return suite.model_copy(update={"recipes": resolved_recipes}), raw_text


def load_suite(path: Path | str) -> Suite:
    """Load and validate a ``Suite`` YAML file from disk.

    职责：
      读取发卷清单 YAML，校验重复键与全部 Pydantic 模型约束，并将 ``recipes``
      列表中的相对路径按清单文件所在目录解析为规范化绝对路径字符串。

    输入要求：
      - ``path`` 指向存在的 UTF-8 YAML 文件，顶层必须为映射（mapping）。

    边界情况与失败方式：
      - 文件不存在或不可读时抛出 ``FileNotFoundError`` / ``OSError``。
      - YAML 语法错误、存在重复键或顶层非映射时抛出 ``ValueError``。
      - 任何字段校验失败（如空 ``tiers`` / ``splits`` / ``recipes`` 或负 ``master_seed``）
        时抛出 ``pydantic.ValidationError``。
    """
    suite, _raw_text = load_suite_with_text(path)
    return suite
