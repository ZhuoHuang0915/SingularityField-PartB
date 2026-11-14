"""Helpers for configuring the explicit psi singularities."""

import numpy as np


__all__ = [
    "get_psi_singularity_settings",
    "build_point_singularities_from_config",
    "expand_manual_singularity_mirrors",
    "get_manual_singularity_mirror_axis_info",
    "generate_random_point_singularities",
]


def get_psi_singularity_settings():
    """Return the shared singularity settings used by psi optimization."""
    return {
        # Random candidate initialization and relaxed charge magnitudes.
        'qPattern': 'balanced',
        'randomSingularitySeed': 4321,
        'randomSingularityDensityThreshold': 0.1,
        'singularityChargeInitialMagnitude': 0.5,
        'singularityChargeThreshold': 0.8,
        # Keep charges relaxed initially, then ramp the ternarization loss.
        'singularityChargeTernaryLossInitialWeight': 0.0,
        'singularityChargeTernaryLossStartEpoch': 200,
        'singularityChargeTernaryLossWarmupEpochs': 100,
        # Coordinate updates and clearance from boundaries and density voids.
        'singularityCoordinateFreezeAfterEpoch': -1,
        'singularityProjectionIterations': 4,
        'singularityBoundaryMargin': 3.0,
        'singularityAxisOptimizationMargin': 3.0,
        'singularityAvoidDensityVoids': True,
        'singularityDensityVoidThreshold': 0.1,
        'singularityDensityVoidMargin': 3.0,
        'singularityDensityVoidClearanceSamples': 16,
        'singularityMaterialProjectionOffsetFraction': 0.17320508075688773,
        'singularityAtan2CoreRadius': 0.01,
        # Loss limits and independent feasibility-check limits.
        'singularityFailureLimit': 0.8,
        'singularityFailureCheckLimit': 1.0,
        'singularitySeparationMinDistance': 2.0,
        'singularitySeparationCheckMinDistance': 1.5,
        # Resin von Mises failure inside each neighborhood.
        'singularityFailureNeighborhoodThreshold': 0.5,
        'singularityFailureDensityThreshold': 0.1,
        'singularityFailureSoftmaxTau': 0.05,
        'singularityFailureSensitivityClip': 1.0e3,
        # Smooth material blending near singularities and sensitivity limits.
        'singularityElementRadius': 0.75,
        'singularityElementKernelPower': 2.0,
        'singularityIndicatorSensitivityClip': 0.0,
        'psiComplianceSensitivityClip': 0.0,  # Zero disables dC/dtheta clipping.
    }


def get_manual_singularity_mirror_axis_info(top_opt):
    if bool(top_opt.symYAxis.get("isOn", False)):
        return {"kind": "vertical", "coord": float(top_opt.symYAxis["midPt"])}
    if bool(top_opt.symXAxis.get("isOn", False)):
        return {"kind": "horizontal", "coord": float(top_opt.symXAxis["midPt"])}
    return None


def get_random_singularity_coordinate_bounds(top_opt, settings):
    margin = max(0.0, float(settings.get("singularityBoundaryMargin", 0.0)))
    x_min = float(top_opt.FE.bb_xmin) + margin
    x_max = float(top_opt.FE.bb_xmax) - margin
    y_min = float(top_opt.FE.bb_ymin) + margin
    y_max = float(top_opt.FE.bb_ymax) - margin

    if x_min > x_max:
        x_min = x_max = 0.5 * (
            float(top_opt.FE.bb_xmin) + float(top_opt.FE.bb_xmax)
        )
    if y_min > y_max:
        y_min = y_max = 0.5 * (
            float(top_opt.FE.bb_ymin) + float(top_opt.FE.bb_ymax)
        )

    axis_info = get_manual_singularity_mirror_axis_info(top_opt)
    if axis_info is not None:
        axis_margin = float(settings.get("singularityAxisOptimizationMargin", 0.0))
        if axis_info["kind"] == "vertical":
            x_min = max(
                float(axis_info["coord"]) + axis_margin,
                float(top_opt.FE.bb_xmin),
            )
        else:
            y_min = max(
                float(axis_info["coord"]) + axis_margin,
                float(top_opt.FE.bb_ymin),
            )

    if x_min > x_max:
        raise ValueError("No feasible x-range remains for random psi singularities.")
    if y_min > y_max:
        raise ValueError("No feasible y-range remains for random psi singularities.")
    return x_min, x_max, y_min, y_max


def _as_numpy_material_point_mask(top_opt, points, density_threshold):
    mask = top_opt.buildMaterialPointMask(
        points,
        excludeDensityVoids=bool(
            getattr(top_opt, "psiExcludeDensityVoids", False)
        ),
        densityThreshold=float(density_threshold),
    )
    if hasattr(mask, "detach"):
        return mask.detach().cpu().numpy().astype(bool)
    return np.asarray(mask, dtype=bool).reshape(-1)


def generate_random_point_singularities(
    top_opt,
    settings,
    count=None,
    value_key="q",
    default_value=1.0,
    source="random",
):
    if count is None:
        count = int(settings.get("randomSingularityCount", 0))
    count = max(0, int(count))
    if count == 0:
        return []

    seed = settings.get("seed", settings.get("randomSingularitySeed", None))
    random_generator = np.random.default_rng(None if seed is None else int(seed))
    x_min, x_max, y_min, y_max = get_random_singularity_coordinate_bounds(
        top_opt, settings
    )
    value_pattern = str(
        settings.get(
            f"{value_key}Pattern",
            settings.get("chargePattern", settings.get("randomChargePattern", "")),
        )
    ).strip().lower()
    base_absolute_value = abs(float(default_value)) or 1.0
    # Random initialization has its own density cutoff, independent of the
    # psi training-domain threshold.
    density_threshold = float(settings.get("randomSingularityDensityThreshold", 0.1))

    singularities = []
    attempts = 0
    max_attempts = max(1000, 200 * count)
    while (len(singularities) < count) and (attempts < max_attempts):
        attempts += 1
        point = np.array(
            [[
                random_generator.uniform(x_min, x_max),
                random_generator.uniform(y_min, y_max),
            ]],
            dtype=float,
        )
        if not bool(_as_numpy_material_point_mask(top_opt, point, density_threshold)[0]):
            continue
        index = len(singularities)
        value = float(default_value)
        if value_pattern in ("balanced", "alternate", "alternating"):
            value = base_absolute_value if (index % 2 == 0) else -base_absolute_value
        singularities.append({
            "x": float(point[0, 0]),
            "y": float(point[0, 1]),
            value_key: value,
            "source": source,
            "pair_id": index,
        })

    if len(singularities) < count:
        raise ValueError(
            "Could not generate enough random singularities outside density voids. "
            "Lower the density void threshold or reduce the requested singularity count."
        )
    return singularities


def build_point_singularities_from_config(
    top_opt,
    settings,
    value_key="q",
    default_value=1.0,
):
    config = settings.get("singularities", {})
    if not isinstance(config, dict):
        raise ValueError("Singularity initialization settings must be a dictionary.")
    merged_settings = dict(settings)
    merged_settings.update(config)
    count = int(config.get("count", settings.get("psiSingularityCount", 0)))
    charge = float(config.get(value_key, default_value))
    return generate_random_point_singularities(
        top_opt,
        merged_settings,
        count=count,
        value_key=value_key,
        default_value=charge,
        source="random",
    )


def mirror_singularity_point(
    singularity,
    axis_info,
    value_key,
):
    mirrored = dict(singularity)
    if axis_info["kind"] == "vertical":
        mirrored["x"] = (
            2.0 * float(axis_info["coord"]) - float(singularity["x"])
        )
        mirrored["y"] = float(singularity["y"])
    else:
        mirrored["x"] = float(singularity["x"])
        mirrored["y"] = (
            2.0 * float(axis_info["coord"]) - float(singularity["y"])
        )
    mirrored[value_key] = -float(singularity[value_key])
    return mirrored


def expand_manual_singularity_mirrors(
    top_opt,
    singularities,
    value_key="q",
    source="manual",
):
    axis_info = get_manual_singularity_mirror_axis_info(top_opt)
    expanded = []
    for index, singularity in enumerate(singularities):
        pair_id = int(singularity.get("pair_id", index))
        primary = dict(singularity)
        primary["source"] = primary.get("source", source)
        primary["pair_id"] = pair_id
        primary["mirror_role"] = "primary" if axis_info is not None else "single"
        primary["is_mirror"] = False
        primary["has_mirror"] = False

        if axis_info is None:
            expanded.append(primary)
            continue

        mirrored = mirror_singularity_point(
            primary,
            axis_info,
            value_key,
        )
        mirrored["source"] = primary["source"]
        mirrored["pair_id"] = pair_id
        mirrored["mirror_role"] = "mirror"
        mirrored["is_mirror"] = True
        mirrored["has_mirror"] = False
        mirrored["mirror_of"] = pair_id
        primary["has_mirror"] = True
        expanded.extend([primary, mirrored])
    return expanded
