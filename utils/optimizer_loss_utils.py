import numpy as np
import torch


def _psi_space_singularity_indicator_at_points(top_opt, points, eps=1.0e-8):
    kernel = top_opt.computePsiIndividualSingularityIndicatorsAtPointsTorch(
        points
    )
    if kernel.shape[1] == 0:
        return torch.zeros((points.shape[0],), device=points.device, dtype=points.dtype)

    factor = torch.clamp(1.0 - kernel, 0.0, 1.0)
    indicator = 1.0 - torch.prod(factor, dim=1)
    return torch.clamp(indicator, 0.0, 1.0)


def psi_spacing_loss(top_opt, gradNorm, points=None, eps=1.0e-8,
                     densityWeight=None):
    targetOmega = max(
        float(
            getattr(
                top_opt,
                'psiOmega0',
                2.0*np.pi*getattr(top_opt, 'psiTargetGradNorm', 1.0)
            )
        ),
        float(eps)
    )
    residual = (2.0*np.pi*gradNorm - targetOmega)/targetOmega
    residual_sq = torch.reshape(residual*residual, (-1,))

    if(
        (points is None)
        or (not bool(getattr(top_opt, 'psiSpaceUseSingularityMask', False)))
    ):
        return torch.mean(residual_sq)

    points = torch.as_tensor(points, device=gradNorm.device, dtype=gradNorm.dtype)
    points = points.reshape((-1, points.shape[-1]))
    if(points.shape[0] != residual_sq.shape[0]):
        return torch.mean(residual_sq)

    density_weight = _psi_space_density_weight(
        top_opt,
        points,
        densityWeight=densityWeight,
    )
    indicator = _psi_space_singularity_indicator_at_points(top_opt, points, eps=eps)
    if bool(getattr(top_opt, 'psiSpaceDetachSingularityMask', True)):
        indicator = indicator.detach()
    mask_weight = density_weight*(1.0 - indicator)
    normalizer = torch.sum(mask_weight).clamp_min(float(eps))
    return torch.sum(mask_weight*residual_sq)/normalizer


def _psi_space_density_weight(top_opt, points, densityWeight=None):
    """Return the paper's stop-gradient physical-density weight for L_space."""
    points_detached = points.detach()
    if densityWeight is None:
        density = top_opt.sampleMaterialDensityAtPointsTorch(points_detached)
    else:
        density = densityWeight
    density = torch.as_tensor(
        density,
        device=points.device,
        dtype=points.dtype,
    ).reshape(-1)
    return torch.clamp(density.detach(), 0.0, 1.0)


def psi_singularity_separation_loss(top_opt, eps=1.0e-8):
    # Minimum-distance ReLU hinge for active q-controlled base psi singularities.
    coords, charges, _weights = top_opt.getCurrentPsiBaseSingularityTensors(
        device=top_opt.device, dtype=torch.float32
    )
    if coords.shape[0] <= 1:
        return torch.zeros((), device=top_opt.device, dtype=torch.float32)

    min_distance = max(
        0.0,
        float(getattr(top_opt, 'psiSingularitySeparationMinDistance', 0.0))
    )
    if min_distance <= 0.0:
        return torch.zeros((), device=top_opt.device, dtype=torch.float32)

    charge_magnitude = torch.abs(charges)
    pair_diff = coords.unsqueeze(0) - coords.unsqueeze(1)
    pair_dist = torch.sqrt(torch.sum(pair_diff*pair_diff, dim=2) + float(eps))
    pair_mask = torch.triu(
        torch.ones(pair_dist.shape, device=pair_dist.device, dtype=torch.bool),
        diagonal=1
    )
    if(torch.count_nonzero(pair_mask) == 0):
        return torch.zeros((), device=top_opt.device, dtype=torch.float32)

    pair_weights = charge_magnitude.unsqueeze(0)*charge_magnitude.unsqueeze(1)
    normalized_residual = torch.relu(
        1.0 - pair_dist/float(min_distance)
    )
    normalized_residual_sq = normalized_residual**2
    pair_weights = pair_weights[pair_mask]
    normalizer = torch.sum(pair_weights).clamp_min(float(eps))
    return torch.sum(pair_weights*normalized_residual_sq[pair_mask])/normalizer


def psi_total_loss(top_opt, lambda1, LSpace,
                   lambdaCompliance=0.0, LCompliance=None,
                   lambdaSingularityFailure=0.0, LSingularityFailure=None,
                   lambdaCurvature=0.0, LCurvature=None,
                   lambdaChargeTernary=0.0, LChargeTernary=None,
                   lambdaSeparation=0.0, LSeparation=None):
    loss = lambda1*LSpace
    if (LCompliance is not None) and (float(lambdaCompliance) != 0.0):
        loss = loss + float(lambdaCompliance)*LCompliance
    if (
        (LSingularityFailure is not None)
        and (float(lambdaSingularityFailure) != 0.0)
    ):
        loss = loss + float(lambdaSingularityFailure)*LSingularityFailure
    if (LCurvature is not None) and (float(lambdaCurvature) != 0.0):
        loss = loss + float(lambdaCurvature)*LCurvature
    if (LChargeTernary is not None) and (float(lambdaChargeTernary) != 0.0):
        loss = loss + float(lambdaChargeTernary)*LChargeTernary
    if (LSeparation is not None) and (float(lambdaSeparation) != 0.0):
        loss = loss + float(lambdaSeparation)*LSeparation
    return loss
