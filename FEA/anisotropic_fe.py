"""Anisotropic finite-element analysis for variable-stiffness composites.

The formulation follows Tian et al. (2022), Section 3: each Q4 element uses
one fiber angle at its center and the element stiffness is assembled as
K_e = int B^T T(theta) D0 T(theta)^T B dOmega.
"""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve
import cvxopt
import cvxopt.cholmod

from .principal_stress import (
    EDOF_TO_Q4_PERMUTATION,
    GAUSS_POINTS,
    compute_B_matrix,
)


def orthotropic_plane_stress_matrix(material_property):
    """Return the local orthotropic plane-stress stiffness matrix D0."""
    material = dict(material_property or {})
    ex = float(material.get("Ex", material.get("E_x", material.get("E1", 1.0))))
    ey = float(material.get("Ey", material.get("E_y", material.get("E2", 0.05))))
    gxy = float(material.get("Gxy", material.get("G_xy", material.get("G12", 0.03))))
    nuxy = float(material.get("nuxy", material.get("nu_xy", material.get("nu12", 0.3))))
    nuyx = float(material.get("nuyx", material.get("nu_yx", material.get("nu21", nuxy*ey/ex))))

    denom = 1.0 - nuxy*nuyx
    if denom <= 0.0:
        raise ValueError("Orthotropic material must satisfy 1 - nuxy*nuyx > 0.")
    return np.array([
        [ex/denom, nuxy*ey/denom, 0.0],
        [nuxy*ey/denom, ey/denom, 0.0],
        [0.0, 0.0, gxy],
    ], dtype=float)


def isotropic_plane_stress_matrix(material_property):
    """Return an isotropic plane-stress matrix for resin-like singular cells."""
    material = dict(material_property or {})
    e = float(material.get("E", material.get("Er", material.get("E_r", 0.03))))
    nu = float(material.get("nu", material.get("nur", material.get("nu_r", 0.3))))
    denom = 1.0 - nu*nu
    if e <= 0.0:
        raise ValueError("Isotropic singularity modulus must be positive.")
    if denom <= 0.0:
        raise ValueError("Isotropic singularity material must satisfy 1 - nu^2 > 0.")
    return (e/denom)*np.array([
        [1.0, nu, 0.0],
        [nu, 1.0, 0.0],
        [0.0, 0.0, 0.5*(1.0 - nu)],
    ], dtype=float)


def simp_density_interpolation(density, penal=3.0, density_floor=1.0e-3):
    """Return the paper's SIMP stiffness scale and density derivative.

    The minimum relative stiffness is applied after penalization,

        s(rho) = rho_min + (1 - rho_min)*rho**p,

    so that void and solid elements retain the exact endpoint scales
    ``rho_min`` and one, respectively.
    """
    density = np.asarray(density, dtype=float).reshape(-1)
    if np.any(~np.isfinite(density)):
        raise ValueError("SIMP density values must be finite.")

    penal_value = float(penal)
    if not np.isfinite(penal_value) or penal_value < 1.0:
        raise ValueError("SIMP penalization exponent must be finite and at least one.")

    floor_value = float(density_floor)
    if not np.isfinite(floor_value) or floor_value < 0.0 or floor_value >= 1.0:
        raise ValueError("SIMP density floor must satisfy 0 <= rho_min < 1.")

    clipped_density = np.clip(density, 0.0, 1.0)
    solid_fraction = 1.0 - floor_value
    density_scale = (
        floor_value
        + solid_fraction*np.power(clipped_density, penal_value)
    )

    ddensity_scale_ddensity = np.zeros_like(density)
    active_density = np.logical_and(density >= 0.0, density <= 1.0)
    if penal_value == 1.0:
        ddensity_scale_ddensity[active_density] = solid_fraction
    else:
        ddensity_scale_ddensity[active_density] = (
            solid_fraction
            * penal_value
            * np.power(clipped_density[active_density], penal_value - 1.0)
        )
    return density_scale, ddensity_scale_ddensity


def transformation_matrix(theta):
    """Vectorized strain transformation matrix T(theta) from Tian et al."""
    theta = np.asarray(theta, dtype=float).reshape(-1)
    c = np.cos(theta)
    s = np.sin(theta)
    cs = c*s
    c2 = c*c
    s2 = s*s

    t = np.zeros((theta.size, 3, 3), dtype=float)
    t[:, 0, 0] = c2
    t[:, 0, 1] = s2
    t[:, 0, 2] = -2.0*cs
    t[:, 1, 0] = s2
    t[:, 1, 1] = c2
    t[:, 1, 2] = 2.0*cs
    t[:, 2, 0] = cs
    t[:, 2, 1] = -cs
    t[:, 2, 2] = c2 - s2
    return t


def transformation_matrix_derivative(theta):
    """Vectorized derivative dT(theta)/dtheta."""
    theta = np.asarray(theta, dtype=float).reshape(-1)
    c = np.cos(theta)
    s = np.sin(theta)
    cs = c*s
    c2_minus_s2 = c*c - s*s

    dt = np.zeros((theta.size, 3, 3), dtype=float)
    dt[:, 0, 0] = -2.0*cs
    dt[:, 0, 1] = 2.0*cs
    dt[:, 0, 2] = -2.0*c2_minus_s2
    dt[:, 1, 0] = 2.0*cs
    dt[:, 1, 1] = -2.0*cs
    dt[:, 1, 2] = 2.0*c2_minus_s2
    dt[:, 2, 0] = c2_minus_s2
    dt[:, 2, 1] = -c2_minus_s2
    dt[:, 2, 2] = -4.0*cs
    return dt


def _get_material_value(material, names, default):
    for name in names:
        if name in material:
            return float(material[name])
    return float(default)


def resin_von_mises_strength(strength_property=None, fallback_strength_property=None):
    """Return the isotropic yield strength used by the von Mises criterion."""
    material = dict(strength_property or {})
    fallback = dict(fallback_strength_property or {})
    default_strength = _get_material_value(fallback, ("T2t", "Yt", "Y_t"), 48.0)
    s_iso = _get_material_value(
        material,
        (
            "Siso",
            "S_iso",
            "sigmaIso",
            "sigma_iso",
            "yieldStrength",
            "isotropicStrength",
            "St",
            "S_t",
        ),
        default_strength,
    )
    if s_iso <= 0.0:
        raise ValueError("Von Mises isotropic strength 'Siso' must be positive.")
    return {"Siso": s_iso}


def compute_von_mises_isotropic_failure_index(global_stress, strength_property=None,
                                              fallback_strength_property=None,
                                              eps=1.0e-12):
    """Compute the plane-stress von Mises yield index for isotropic resin cells."""
    stress = np.asarray(global_stress, dtype=float).reshape(-1, 3)
    strengths = resin_von_mises_strength(
        strength_property,
        fallback_strength_property=fallback_strength_property,
    )
    s_iso = strengths["Siso"]

    sx = stress[:, 0]
    sy = stress[:, 1]
    txy = stress[:, 2]

    vm2 = np.maximum(sx*sx + sy*sy - sx*sy + 3.0*txy*txy, 0.0)
    sigma_vm = np.sqrt(vm2)
    gamma = sigma_vm/s_iso

    dgamma_dstress = np.zeros_like(stress)
    active = sigma_vm > float(eps)
    if np.any(active):
        safe_vm = sigma_vm[active]
        dgamma_dstress[active, 0] = (2.0*sx[active] - sy[active])/(2.0*safe_vm*s_iso)
        dgamma_dstress[active, 1] = (2.0*sy[active] - sx[active])/(2.0*safe_vm*s_iso)
        dgamma_dstress[active, 2] = 3.0*txy[active]/(safe_vm*s_iso)

    avg = 0.5*(sx + sy)
    half_diff = 0.5*(sx - sy)
    radius = np.sqrt(np.maximum(half_diff*half_diff + txy*txy, 0.0))
    sigma1 = avg + radius
    sigma2 = avg - radius
    principal_stress = np.column_stack((sigma1, sigma2))
    return gamma, dgamma_dstress, strengths, principal_stress


def aggregate_singularity_resin_failure(
        resin_failure_index,
        evaluation_mask,
        charge_weights,
        failure_limit=1.0,
        softmax_tau=0.05):
    """Evaluate the per-singularity smooth maximum and the local failure loss.

    ``evaluation_mask[k, e]`` is the hard membership indicator of element
    ``e`` in the set A_k.  The mask is intentionally not used as a continuous
    weight: all selected elements contribute their pure resin von Mises index
    equally to the normalized log-sum-exp.  Empty sets have local index zero,
    and the loss is always normalized by the total number of candidate
    singularities, including empty or inactive candidates.
    """
    gamma = np.asarray(resin_failure_index, dtype=float).reshape(-1)
    mask = np.asarray(evaluation_mask, dtype=bool)
    if mask.ndim == 1:
        mask = mask.reshape(1, -1)
    if mask.ndim != 2 or mask.shape[1] != gamma.size:
        raise ValueError(
            "evaluation_mask must have shape (num_singularities, num_elements); "
            f"got {mask.shape} for {gamma.size} elements."
        )

    num_singularities = int(mask.shape[0])
    weights = np.asarray(charge_weights, dtype=float).reshape(-1)
    if weights.size != num_singularities:
        raise ValueError(
            "charge_weights size mismatch: "
            f"expected {num_singularities}, got {weights.size}."
        )
    if np.any(~np.isfinite(weights)) or np.any(weights < 0.0):
        raise ValueError("charge_weights must be finite and nonnegative.")

    tau = max(float(softmax_tau), 1.0e-12)
    limit = float(failure_limit)
    local_index = np.zeros((num_singularities,), dtype=float)
    selected_count = np.count_nonzero(mask, axis=1).astype(int)
    dloss_dgamma = np.zeros_like(gamma)
    dloss_dcharge_weights = np.zeros_like(weights)
    loss = 0.0

    if num_singularities == 0:
        return {
            "loss": 0.0,
            "local_index": local_index,
            "selected_count": selected_count,
            "dloss_dgamma": dloss_dgamma,
            "dloss_dcharge_weights": dloss_dcharge_weights,
        }

    inv_num_singularities = 1.0/float(num_singularities)
    for singularity_index in range(num_singularities):
        active = mask[singularity_index]
        count = int(selected_count[singularity_index])
        if count == 0:
            continue
        selected_gamma = gamma[active]
        if np.any(~np.isfinite(selected_gamma)):
            raise ValueError(
                "resin_failure_index must be finite on every selected element."
            )

        scaled = selected_gamma/tau
        scaled_max = float(np.max(scaled))
        exponential = np.exp(scaled - scaled_max)
        exponential_sum = float(np.sum(exponential))
        if exponential_sum <= 0.0 or not np.isfinite(exponential_sum):
            raise FloatingPointError("Invalid resin failure log-sum-exp normalization.")
        local_value = tau*(
            np.log(exponential_sum/float(count)) + scaled_max
        )
        local_index[singularity_index] = float(local_value)

        excess = max(float(local_value) - limit, 0.0)
        local_penalty = excess*excess
        dloss_dcharge_weights[singularity_index] = (
            local_penalty*inv_num_singularities
        )
        loss += weights[singularity_index]*local_penalty*inv_num_singularities
        if excess > 0.0 and weights[singularity_index] > 0.0:
            dlocal_dgamma = exponential/exponential_sum
            scale = (
                2.0
                * weights[singularity_index]
                * excess
                * inv_num_singularities
            )
            dloss_dgamma[active] += scale*dlocal_dgamma

    return {
        "loss": float(loss),
        "local_index": local_index,
        "selected_count": selected_count,
        "dloss_dgamma": dloss_dgamma,
        "dloss_dcharge_weights": dloss_dcharge_weights,
    }


class AnisotropicFE:
    """Sparse Q4 FEA with elementwise orthotropic fiber angles."""

    def __init__(self, fe, material_property=None, singularity_material=None):
        if getattr(fe, "numDOFPerNode", None) != 2:
            raise ValueError("AnisotropicFE only supports 2D structural FE models.")
        if not hasattr(fe, "nelx") or not hasattr(fe, "nely"):
            raise ValueError("AnisotropicFE currently supports rectangular Q4 meshes only.")

        self.baseFE = fe
        self.materialProperty = dict(material_property or {})
        self.D0 = orthotropic_plane_stress_matrix(self.materialProperty)
        self.singularityMaterialProperty = (
            None if singularity_material is None else dict(singularity_material)
        )
        self.DSingularity = (
            None
            if self.singularityMaterialProperty is None
            else isotropic_plane_stress_matrix(self.singularityMaterialProperty)
        )

        self.nelx = fe.nelx
        self.nely = fe.nely
        self.elemSize = np.asarray(fe.elemSize, dtype=float)
        self.numElems = fe.numElems
        self.numDOFPerNode = fe.numDOFPerNode
        self.ndof = fe.ndof
        self.fixed = np.asarray(fe.fixed, dtype=int)
        self.free = np.asarray(fe.free, dtype=int)
        self.f = np.asarray(fe.f, dtype=float)
        self.edofMat = np.asarray(fe.edofMat, dtype=int)
        self.iK = np.asarray(fe.iK, dtype=int)
        self.jK = np.asarray(fe.jK, dtype=int)
        self.penal = float(getattr(fe, "penal", 1.0))
        self.u = np.zeros((self.ndof, 1), dtype=float)
        self.lastCompliance = None
        self.lastDComplianceDTheta = None
        self.lastDComplianceDDensity = None
        self.lastDComplianceDIndicator = None
        self.lastSingularityIndicator = None

        self._singularityKe = (
            None if self.DSingularity is None
            else self._constant_element_stiffness_matrix(self.DSingularity)
        )

    def _constant_element_stiffness_matrix(self, d_matrix):
        d_matrix = np.asarray(d_matrix, dtype=float).reshape(3, 3)
        det_j = 0.25*float(self.elemSize[0])*float(self.elemSize[1])
        ke_q4 = np.zeros((8, 8), dtype=float)
        for xi, eta in GAUSS_POINTS:
            b = compute_B_matrix(float(self.elemSize[0]), float(self.elemSize[1]), xi, eta)
            ke_q4 += det_j*np.einsum("ai,ab,bj->ij", b, d_matrix, b)

        perm = EDOF_TO_Q4_PERMUTATION
        ke = np.zeros_like(ke_q4)
        ke[perm[:, None], perm[None, :]] = ke_q4
        return 0.5*(ke + ke.T)

    def _get_element_material_matrices(self):
        return np.broadcast_to(
            self.D0.reshape(1, 3, 3),
            (self.numElems, 3, 3),
        )

    def _element_stiffness_matrices(self, theta, singularity_indicator=None):
        theta = np.asarray(theta, dtype=float).reshape(-1)
        if theta.size != self.numElems:
            raise ValueError(
                f"theta size mismatch: expected {self.numElems}, got {theta.size}."
            )

        t = transformation_matrix(theta)
        dt = transformation_matrix_derivative(theta)
        d0 = self._get_element_material_matrices()
        d = np.einsum("eab,ebc,edc->ead", t, d0, t)
        dd = (
            np.einsum("eab,ebc,edc->ead", dt, d0, t)
            + np.einsum("eab,ebc,edc->ead", t, d0, dt)
        )

        det_j = 0.25*float(self.elemSize[0])*float(self.elemSize[1])
        ke_q4 = np.zeros((self.numElems, 8, 8), dtype=float)
        dke_q4 = np.zeros_like(ke_q4)
        for xi, eta in GAUSS_POINTS:
            b = compute_B_matrix(float(self.elemSize[0]), float(self.elemSize[1]), xi, eta)
            ke_q4 += det_j*np.einsum("ai,eab,bj->eij", b, d, b)
            dke_q4 += det_j*np.einsum("ai,eab,bj->eij", b, dd, b)

        perm = EDOF_TO_Q4_PERMUTATION
        ke = np.zeros_like(ke_q4)
        dke = np.zeros_like(dke_q4)
        ke[:, perm[:, None], perm[None, :]] = ke_q4
        dke[:, perm[:, None], perm[None, :]] = dke_q4
        ke = 0.5*(ke + np.swapaxes(ke, 1, 2))
        dke = 0.5*(dke + np.swapaxes(dke, 1, 2))
        dke_dindicator = None

        if singularity_indicator is not None:
            if self._singularityKe is None:
                raise ValueError(
                    "singularity_indicator was provided, but no isotropic "
                    "singularity material was configured."
                )
            indicator = np.asarray(singularity_indicator, dtype=float).reshape(-1)
            if indicator.size != self.numElems:
                raise ValueError(
                    "singularity_indicator size mismatch: "
                    f"expected {self.numElems}, got {indicator.size}."
                )
            indicator = np.clip(indicator, 0.0, 1.0)
            weight = indicator.reshape(-1, 1, 1)
            dke_dindicator = self._singularityKe.reshape(1, 8, 8) - ke
            ke = (1.0 - weight)*ke + weight*self._singularityKe.reshape(1, 8, 8)
            # Isotropic resin-like cells do not depend on the fiber angle theta.
            dke = (1.0 - weight)*dke

        return ke, dke, dke_dindicator

    def _solve_free_dofs(self, k_free):
        rhs = self.f[self.free, 0]
        return self._solve_linear_rhs(k_free, rhs)

    def _solve_linear_rhs(self, k_free, rhs):
        rhs = np.asarray(rhs, dtype=float).reshape(-1)
        try:
            k_coo = k_free.tocoo()
            k_cvx = cvxopt.spmatrix(
                k_coo.data,
                k_coo.row.astype(int),
                k_coo.col.astype(int),
            )
            b_cvx = cvxopt.matrix(rhs)
            cvxopt.cholmod.linsolve(k_cvx, b_cvx)
            return np.asarray(b_cvx).reshape(-1)
        except Exception:
            return np.asarray(spsolve(k_free, rhs), dtype=float).reshape(-1)

    def _isotropic_stress_operators(self):
        if self.DSingularity is None:
            raise ValueError(
                "Resin failure index requested, but no isotropic singularity "
                "material was configured."
            )
        operator = np.zeros((self.numElems, 3, 8), dtype=float)
        perm = EDOF_TO_Q4_PERMUTATION
        b = compute_B_matrix(float(self.elemSize[0]), float(self.elemSize[1]), 0.0, 0.0)
        op_q4 = np.einsum("ab,bi->ai", self.DSingularity, b)
        operator[:, :, perm] += op_q4.reshape(1, 3, 8)
        return operator

    def solve_compliance_with_resin_failure(
            self,
            density,
            theta,
            penal=None,
            density_floor=1.0e-3,
            singularity_indicator=None,
            singularity_failure_mask=None,
            singularity_failure_charge_weights=None,
            resin_strength_property=None,
            singularity_failure_limit=1.0,
            singularity_failure_softmax_tau=0.05):
        """Solve equilibrium, compliance, and the local resin safety objective.

        The failure part implements the sets and equations in Sections 2.3 and
        4.1 of the paper.  Only elements selected by ``singularity_failure_mask``
        are evaluated, and every selected element uses the isotropic resin von
        Mises criterion.  Regular fiber elements have no failure criterion in
        this response.
        """
        density = np.asarray(density, dtype=float).reshape(-1)
        theta = np.asarray(theta, dtype=float).reshape(-1)
        if density.size != self.numElems:
            raise ValueError(
                f"density size mismatch: expected {self.numElems}, got {density.size}."
            )
        if theta.size != self.numElems:
            raise ValueError(
                f"theta size mismatch: expected {self.numElems}, got {theta.size}."
            )

        indicator = None
        if singularity_indicator is not None:
            indicator = np.asarray(singularity_indicator, dtype=float).reshape(-1)
            if indicator.size != self.numElems:
                raise ValueError(
                    "singularity_indicator size mismatch: "
                    f"expected {self.numElems}, got {indicator.size}."
                )

        if singularity_failure_mask is None:
            failure_mask = np.zeros((0, self.numElems), dtype=bool)
        else:
            failure_mask = np.asarray(singularity_failure_mask, dtype=bool)
            if failure_mask.ndim == 1:
                failure_mask = failure_mask.reshape(1, -1)
            if failure_mask.ndim != 2 or failure_mask.shape[1] != self.numElems:
                raise ValueError(
                    "singularity_failure_mask must have shape "
                    f"(num_singularities, {self.numElems}); got {failure_mask.shape}."
                )
        num_singularities = int(failure_mask.shape[0])
        if singularity_failure_charge_weights is None:
            failure_charge_weights = np.ones((num_singularities,), dtype=float)
        else:
            failure_charge_weights = np.asarray(
                singularity_failure_charge_weights,
                dtype=float,
            ).reshape(-1)
            if failure_charge_weights.size != num_singularities:
                raise ValueError(
                    "singularity_failure_charge_weights size mismatch: "
                    f"expected {num_singularities}, "
                    f"got {failure_charge_weights.size}."
                )


        penal_value = self.penal if penal is None else float(penal)
        density_scale, ddensity_scale_ddensity = simp_density_interpolation(
            density,
            penal=penal_value,
            density_floor=density_floor,
        )

        (
            ke,
            dke,
            dke_dindicator,
        ) = (
            self._element_stiffness_matrices(
                theta,
                singularity_indicator=indicator,
            )
        )
        stiffness_values = (
            ke.reshape(self.numElems, 64).T*density_scale.reshape(1, -1)
        ).flatten(order="F")
        k_global = coo_matrix(
            (stiffness_values, (self.iK, self.jK)),
            shape=(self.ndof, self.ndof),
        ).tocsc()
        k_free = k_global[self.free, :][:, self.free].tocsc()

        self.u = np.zeros((self.ndof, 1), dtype=float)
        self.u[self.free, 0] = self._solve_free_dofs(k_free)
        u_elem = self.u[self.edofMat].reshape(self.numElems, 8)

        elem_energy_unscaled = np.einsum("ei,eij,ej->e", u_elem, ke, u_elem)
        self.Jelem = density_scale*elem_energy_unscaled
        compliance = float(np.dot(self.f[:, 0], self.u[:, 0]))
        dcompliance_ddensity = -ddensity_scale_ddensity*elem_energy_unscaled
        dcompliance_dtheta = -density_scale*np.einsum(
            "ei,eij,ej->e",
            u_elem,
            dke,
            u_elem,
        )
        dcompliance_dindicator = None
        if dke_dindicator is not None:
            dcompliance_dindicator = -density_scale*np.einsum(
                "ei,eij,ej->e",
                u_elem,
                dke_dindicator,
                u_elem,
            )

        failure_evaluation_mask = np.any(failure_mask, axis=0)
        resin_stress = np.full((self.numElems, 3), np.nan, dtype=float)
        resin_principal_stress = np.full((self.numElems, 2), np.nan, dtype=float)
        resin_failure_index = np.full((self.numElems,), np.nan, dtype=float)
        dgamma_resin_dstress = np.zeros((self.numElems, 3), dtype=float)
        resin_stress_operator = self._isotropic_stress_operators()
        if np.any(failure_evaluation_mask):
            evaluated_stress = np.einsum(
                "eai,ei->ea",
                resin_stress_operator[failure_evaluation_mask],
                u_elem[failure_evaluation_mask],
            )
            (
                evaluated_gamma,
                evaluated_dgamma,
                resin_strengths,
                evaluated_principal_stress,
            ) = compute_von_mises_isotropic_failure_index(
                evaluated_stress,
                strength_property=resin_strength_property,
            )
            resin_stress[failure_evaluation_mask] = evaluated_stress
            resin_principal_stress[failure_evaluation_mask] = (
                evaluated_principal_stress
            )
            resin_failure_index[failure_evaluation_mask] = evaluated_gamma
            dgamma_resin_dstress[failure_evaluation_mask] = evaluated_dgamma
        else:
            resin_strengths = resin_von_mises_strength(
                resin_strength_property,
            )

        aggregation = aggregate_singularity_resin_failure(
            resin_failure_index,
            failure_mask,
            failure_charge_weights,
            failure_limit=singularity_failure_limit,
            softmax_tau=singularity_failure_softmax_tau,
        )
        singularity_failure_loss = float(aggregation["loss"])
        singularity_failure_local_index = aggregation["local_index"]
        singularity_failure_selected_count = aggregation["selected_count"]
        dloss_dgamma = aggregation["dloss_dgamma"]

        dsingularity_failure_dtheta = np.zeros((self.numElems,), dtype=float)
        dsingularity_failure_ddensity = np.zeros((self.numElems,), dtype=float)
        dsingularity_failure_dindicator = (
            None
            if dke_dindicator is None
            else np.zeros((self.numElems,), dtype=float)
        )
        if np.linalg.norm(dloss_dgamma) > 0.0:
            q_sigma = dloss_dgamma[:, None]*dgamma_resin_dstress
            dloss_du_elem = np.einsum(
                "ea,eai->ei",
                q_sigma,
                resin_stress_operator,
            )
            dloss_du = np.zeros((self.ndof,), dtype=float)
            np.add.at(
                dloss_du,
                self.edofMat.reshape(-1),
                dloss_du_elem.reshape(-1),
            )
            adjoint = np.zeros((self.ndof, 1), dtype=float)
            if np.linalg.norm(dloss_du[self.free]) > 0.0:
                adjoint[self.free, 0] = self._solve_linear_rhs(
                    k_free,
                    dloss_du[self.free],
                )
            adjoint_elem = adjoint[self.edofMat].reshape(self.numElems, 8)
            dsingularity_failure_dtheta = -density_scale*np.einsum(
                "ei,eij,ej->e",
                adjoint_elem,
                dke,
                u_elem,
            )
            dsingularity_failure_ddensity = -ddensity_scale_ddensity*np.einsum(
                "ei,eij,ej->e",
                adjoint_elem,
                ke,
                u_elem,
            )
            if dke_dindicator is not None:
                dsingularity_failure_dindicator = -density_scale*np.einsum(
                    "ei,eij,ej->e",
                    adjoint_elem,
                    dke_dindicator,
                    u_elem,
                )

        self.lastCompliance = compliance
        self.lastDComplianceDTheta = dcompliance_dtheta.copy()
        self.lastDComplianceDDensity = dcompliance_ddensity.copy()
        self.lastDComplianceDIndicator = (
            None
            if dcompliance_dindicator is None
            else dcompliance_dindicator.copy()
        )
        self.lastTheta = theta.copy()
        self.lastDensity = density.copy()
        self.lastSingularityIndicator = (
            None if indicator is None else indicator.copy()
        )
        self.lastResinFailureIndex = resin_failure_index.copy()
        self.lastSingularityFailureLocalIndex = (
            singularity_failure_local_index.copy()
        )

        return {
            "u": self.u,
            "Jelem": self.Jelem,
            "compliance": compliance,
            "dcompliance_ddensity": dcompliance_ddensity,
            "dcompliance_dtheta": dcompliance_dtheta,
            "dcompliance_dindicator": dcompliance_dindicator,
            "resin_stress": resin_stress,
            "resin_principal_stress": resin_principal_stress,
            "resin_von_mises_failure_index": resin_failure_index,
            "resin_strengths": resin_strengths,
            "failure_evaluation_mask": failure_evaluation_mask,
            "singularity_failure_mask": failure_mask.copy(),
            "singularity_failure_selected_count": (
                singularity_failure_selected_count.copy()
            ),
            "singularity_failure_loss": singularity_failure_loss,
            "singularity_failure_limit": float(singularity_failure_limit),
            "singularity_failure_max": (
                float(np.max(singularity_failure_local_index))
                if singularity_failure_local_index.size > 0
                else 0.0
            ),
            "singularity_failure_local_index": (
                singularity_failure_local_index.copy()
            ),
            "dsingularity_failure_dtheta": dsingularity_failure_dtheta,
            "dsingularity_failure_ddensity": dsingularity_failure_ddensity,
            "dsingularity_failure_dindicator": dsingularity_failure_dindicator,
            "dsingularity_failure_dcharge_weights": aggregation[
                "dloss_dcharge_weights"
            ],
            "density_scale": density_scale,
            "singularity_indicator": self.lastSingularityIndicator,
        }

    def solve(self, density, theta, penal=None, density_floor=1.0e-3,
              singularity_indicator=None):
        """Solve KU=F and return compliance and dC/dtheta."""
        density = np.asarray(density, dtype=float).reshape(-1)
        theta = np.asarray(theta, dtype=float).reshape(-1)
        if density.size != self.numElems:
            raise ValueError(
                f"density size mismatch: expected {self.numElems}, got {density.size}."
            )
        if theta.size != self.numElems:
            raise ValueError(
                f"theta size mismatch: expected {self.numElems}, got {theta.size}."
            )

        penal_value = self.penal if penal is None else float(penal)
        density_scale, ddensity_scale_ddensity = simp_density_interpolation(
            density,
            penal=penal_value,
            density_floor=density_floor,
        )
        indicator = None
        if singularity_indicator is not None:
            indicator = np.asarray(singularity_indicator, dtype=float).reshape(-1)
        (
            ke,
            dke,
            dke_dindicator,
        ) = self._element_stiffness_matrices(
            theta,
            singularity_indicator=indicator,
        )

        s_k = (ke.reshape(self.numElems, 64).T*density_scale.reshape(1, -1)).flatten(order="F")
        k_global = coo_matrix((s_k, (self.iK, self.jK)), shape=(self.ndof, self.ndof)).tocsc()
        keep = self.free
        k_free = k_global[keep, :][:, keep].tocsc()

        self.u = np.zeros((self.ndof, 1), dtype=float)
        self.u[self.free, 0] = self._solve_free_dofs(k_free)

        u_elem = self.u[self.edofMat].reshape(self.numElems, 8)
        elem_energy_unscaled = np.einsum("ei,eij,ej->e", u_elem, ke, u_elem)
        self.Jelem = density_scale*elem_energy_unscaled
        compliance = float(np.dot(self.f[:, 0], self.u[:, 0]))
        dcompliance_ddensity = -ddensity_scale_ddensity*elem_energy_unscaled
        dcompliance_dtheta = -density_scale*np.einsum("ei,eij,ej->e", u_elem, dke, u_elem)
        dcompliance_dindicator = None
        if dke_dindicator is not None:
            dcompliance_dindicator = -density_scale*np.einsum(
                "ei,eij,ej->e",
                u_elem,
                dke_dindicator,
                u_elem
            )

        self.lastCompliance = compliance
        self.lastDComplianceDTheta = dcompliance_dtheta
        self.lastDComplianceDDensity = dcompliance_ddensity.copy()
        self.lastDComplianceDIndicator = (
            None if dcompliance_dindicator is None else dcompliance_dindicator.copy()
        )
        self.lastTheta = theta.copy()
        self.lastDensity = density.copy()
        self.lastSingularityIndicator = (
            None if indicator is None else np.asarray(indicator, dtype=float).copy()
        )
        return {
            "u": self.u,
            "Jelem": self.Jelem,
            "compliance": compliance,
            "dcompliance_ddensity": dcompliance_ddensity,
            "dcompliance_dtheta": dcompliance_dtheta,
            "dcompliance_dindicator": dcompliance_dindicator,
            "density_scale": density_scale,
            "singularity_indicator": self.lastSingularityIndicator,
        }
