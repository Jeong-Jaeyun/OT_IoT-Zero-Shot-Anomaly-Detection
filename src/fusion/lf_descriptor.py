from __future__ import annotations

import numpy as np


FULL_COMPONENTS = ("spatial", "temporal", "cross")
FULL_DESCRIPTOR_GROUPS = (
    "spatial_core",
    "spatial_lambda",
    "spatial_energy",
    "temporal_core",
    "temporal_frequency",
    "cross",
)
COMPACT_DESCRIPTOR_GROUPS = ("spatial_core", "temporal_core", "cross")
DESCRIPTOR_MODE_GROUPS = {
    "compact": COMPACT_DESCRIPTOR_GROUPS,
    "full": FULL_DESCRIPTOR_GROUPS,
}
COMPONENT_GROUPS = {
    "spatial": ("spatial_core", "spatial_lambda", "spatial_energy"),
    "temporal": ("temporal_core", "temporal_frequency"),
    "cross": ("cross",),
}
GROUP_COMPONENTS = {
    "spatial_core": "spatial",
    "spatial_lambda": "spatial",
    "spatial_energy": "spatial",
    "temporal_core": "temporal",
    "temporal_frequency": "temporal",
    "cross": "cross",
}
FULL_DESCRIPTOR_DIM = 47


def _normalize_components(components: list[str] | tuple[str, ...] | None) -> tuple[str, ...]:
    if components is None:
        return FULL_COMPONENTS
    normalized = tuple(str(component).strip().lower() for component in components)
    allowed = set(FULL_COMPONENTS)
    unknown = sorted(set(normalized) - allowed)
    if unknown:
        raise ValueError(f"Unknown LF descriptor components: {unknown}")
    if not normalized:
        raise ValueError("At least one LF descriptor component is required")
    return normalized


def _dedupe_ordered(values: tuple[str, ...]) -> tuple[str, ...]:
    ordered: list[str] = []
    seen: set[str] = set()
    for value in values:
        if value in seen:
            continue
        ordered.append(value)
        seen.add(value)
    return tuple(ordered)


def _groups_from_components(components: tuple[str, ...]) -> tuple[str, ...]:
    groups: list[str] = []
    for component in components:
        groups.extend(COMPONENT_GROUPS[component])
    return tuple(groups)


def _normalize_descriptor_groups(
    descriptor_groups: list[str] | tuple[str, ...] | None,
    components: list[str] | tuple[str, ...] | None,
    descriptor_mode: str | None,
) -> tuple[str, ...]:
    if descriptor_groups is not None:
        normalized = tuple(str(group).strip().lower() for group in descriptor_groups)
    elif descriptor_mode is not None:
        mode = str(descriptor_mode).strip().lower()
        if mode not in DESCRIPTOR_MODE_GROUPS:
            raise ValueError(f"Unsupported LF descriptor_mode: {descriptor_mode}")
        normalized = DESCRIPTOR_MODE_GROUPS[mode]
    else:
        return _groups_from_components(_normalize_components(components))

    allowed = set(FULL_DESCRIPTOR_GROUPS)
    unknown = sorted(set(normalized) - allowed)
    if unknown:
        raise ValueError(f"Unknown LF descriptor groups: {unknown}")
    normalized = _dedupe_ordered(normalized)
    if not normalized:
        raise ValueError("At least one LF descriptor group is required")
    return normalized


def _components_from_groups(groups: tuple[str, ...]) -> tuple[str, ...]:
    return _dedupe_ordered(tuple(GROUP_COMPONENTS[group] for group in groups))


def _split_spatial_descriptor(spatial_descriptor: np.ndarray) -> dict[str, np.ndarray]:
    spatial = np.asarray(spatial_descriptor, dtype=float).reshape(-1)
    if spatial.size < 4:
        raise ValueError("Spatial descriptor must contain at least 4 core values")
    residual = spatial.size - 4
    if residual % 2 != 0:
        raise ValueError("Spatial descriptor tail must split evenly into lambda and energy groups")
    k_modes = residual // 2
    return {
        "spatial_core": spatial[:4],
        "spatial_lambda": spatial[4 : 4 + k_modes],
        "spatial_energy": spatial[4 + k_modes :],
    }


def _split_temporal_descriptor(temporal_descriptor: np.ndarray) -> dict[str, np.ndarray]:
    temporal = np.asarray(temporal_descriptor, dtype=float).reshape(-1)
    if temporal.size < 4:
        raise ValueError("Temporal descriptor must contain at least 4 core values")
    return {
        "temporal_core": temporal[:4],
        "temporal_frequency": temporal[4:],
    }


def build_lf_descriptor(
    spatial_descriptor: np.ndarray,
    temporal_descriptor: np.ndarray,
    cross_descriptor: np.ndarray,
    components: list[str] | tuple[str, ...] | None = None,
    descriptor_groups: list[str] | tuple[str, ...] | None = None,
    descriptor_mode: str | None = None,
) -> dict[str, object]:
    """Concatenate selected LF descriptor groups into one vector."""
    group_order = _normalize_descriptor_groups(descriptor_groups, components, descriptor_mode)
    component_order = _components_from_groups(group_order)
    parts: list[np.ndarray] = []
    group_dimensions: dict[str, int] = {}
    group_arrays = {
        **_split_spatial_descriptor(spatial_descriptor),
        **_split_temporal_descriptor(temporal_descriptor),
        "cross": np.asarray(cross_descriptor, dtype=float).reshape(-1),
    }
    for name in group_order:
        parts.append(group_arrays[name])
        group_dimensions[name] = int(group_arrays[name].size)
    descriptor = np.concatenate(parts).astype(float)
    if group_order == FULL_DESCRIPTOR_GROUPS and descriptor.size != FULL_DESCRIPTOR_DIM:
        raise ValueError(f"Full LF descriptor must be {FULL_DESCRIPTOR_DIM}-dim, got {descriptor.size}")
    component_dimensions = {
        component: int(sum(group_dimensions[group] for group in COMPONENT_GROUPS[component] if group in group_dimensions))
        for component in component_order
    }
    return {
        "descriptor": descriptor,
        "components": component_order,
        "component_dimensions": component_dimensions,
        "groups": group_order,
        "group_dimensions": group_dimensions,
        "descriptor_mode": "compact" if group_order == COMPACT_DESCRIPTOR_GROUPS else "full" if group_order == FULL_DESCRIPTOR_GROUPS else "custom",
        "dimension": int(descriptor.size),
    }
