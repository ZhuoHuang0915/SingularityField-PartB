# Builds on TOuNN: Topology Optimization using Neural Networks (A. Chandrasekhar and K. Suresh, 2021).

from collections import deque
import copy
import numpy as np
import torch
import torch.optim as optim
from FEA import FE
from FEA.materials import get_material_settings
from modules.examples import build_example
from FEA import AnisotropicFE
from modules.network import TopNet, PsiNet
from torch.autograd import grad
from modules.singularity import (
    build_point_singularities_from_config,
    expand_manual_singularity_mirrors,
    get_manual_singularity_mirror_axis_info,
    get_psi_singularity_settings,
)
from utils.optimizer_fe_utils import build_node_to_elem_adjacency
from utils.autograd_utils import regularized_atan2
from utils.optimizer_loss_utils import (
    psi_singularity_separation_loss,
    psi_spacing_loss,
    psi_total_loss,
)


class NoFeasiblePsiSingularityMaterialError(ValueError):
    """Raised when the current density has no valid material point for psi singularities."""


def _psi_stiffness_stop_candidate(
        earlyStopOn,
        epoch,
        minEpochs,
        complianceConverged,
        singularityFailureConverged,
        densityVolumeFeasible,
        singularitySeparationConverged,
        curvatureConverged):
    """Return whether every enabled stiffness-stop constraint is satisfied."""
    return bool(
        earlyStopOn
        and int(epoch) >= int(minEpochs)
        and complianceConverged
        and singularityFailureConverged
        and densityVolumeFeasible
        and singularitySeparationConverged
        and curvatureConverged
    )


def _psi_failure_stop_satisfied(value, threshold):
    """Treat equality with the prescribed failure limit as feasible."""
    value = float(value);
    threshold = float(threshold);
    return bool(
        np.isfinite(value)
        and np.isfinite(threshold)
        and value <= threshold
    );


def _validate_topology_coupled_psi_settings(psi_settings):
    excludeVoids = bool(
        psi_settings.get(
            'psiExcludeDensityVoids',
            psi_settings.get('excludeDensityVoids', True)
        )
    )
    if(not excludeVoids):
        raise ValueError(
            'Topology-coupled psi requires psiExcludeDensityVoids=True; '
            'otherwise psi training still samples the full domain.'
        )

    avoidDensityVoids = bool(
        psi_settings.get('singularityAvoidDensityVoids', excludeVoids)
    )
    if(not avoidDensityVoids):
        raise ValueError(
            'Topology-coupled psi requires singularityAvoidDensityVoids=True; '
            'otherwise optimized psi singularities can move into topology voids.'
        )


class TopologyOptimizer:
    #-----------------------------#
    @classmethod
    def from_parameters(cls, parameters, *, overrideGPU=False):
        """Construct the example and optimizer from command-line parameters."""
        mesh, bc = build_example(parameters)
        material = get_material_settings()
        matProp = {
            **material['isotropicMaterial'],
            'penal': material['penal'],
            'densityFloor': material['densityFloor'],
        }
        return cls(
            mesh, matProp, bc, nnSettings=None,
            desiredVolumeFraction=parameters['desiredVolumeFraction'],
            densityProjection=None,
            overrideGPU=overrideGPU,
        )

    def __init__(self, mesh, matProp, bc, nnSettings, \
                  desiredVolumeFraction, densityProjection = None, overrideGPU = True):

        self.exampleName = bc['exampleName'];
        self.device = self.setDevice(overrideGPU);
        self.FE = FE(mesh, matProp, bc);
        self.xy = torch.tensor(self.FE.elemCenters, requires_grad = True).\
                                        float().view(-1,2).to(self.device);
        self.xyNode = torch.tensor(self.FE.nodeXY).float().view(-1,2).to(self.device);

        self.desiredVolumeFraction = float(desiredVolumeFraction);
        if(
            (not np.isfinite(self.desiredVolumeFraction))
            or self.desiredVolumeFraction < 0.0
            or self.desiredVolumeFraction > 1.0
        ):
            raise ValueError('desiredVolumeFraction must be finite and in [0, 1].');
        self.density = self.desiredVolumeFraction*np.ones((self.FE.numElems));
        self.symXAxis = bc['symXAxis'];
        self.symYAxis = bc['symYAxis'];

        self.densityProjection = (
            {'isOn': True, 'sharpness': 24.0, 'threshold': 0.5}
            if densityProjection is None else dict(densityProjection)
        );

        inputDim = 2;
        self.topNet = TopNet(nnSettings, inputDim).to(self.device);
        self.objective = 0.;
        self.density = self.clipDensityField(self.density);
        self.nodeToElem = build_node_to_elem_adjacency(self.FE);

        self._initializeRuntimeState();

    #-----------------------------#
    def _initializeNoneState(self, *attrNames):
        for name in attrNames:
            setattr(self, name, None);

    #-----------------------------#
    def _initializeMaterialDensityState(self):
        self._initializeNoneState(
            'nodeStressDensityField',
            'nodeMaterialDensityField',
            'nodeMaterialDensityFieldTorch'
        );

    #-----------------------------#
    def _initializePsiState(self):
        self.psiEnforceSymmetry = False;
        self.psiExcludeDensityVoids = False;
        self.psiDensityVoidThreshold = 0.0;
        self.psiGateInactiveHardChargeSingularityIndicator = False;
        self._initializeNoneState(
            'psiTrainSettings',
            'psiSpacing',
            'psiOmega0',
            'psiTargetGradNorm',
            'psiUseLinearBaseField',
            'psiLinearBaseAxis',
            'psiLinearBaseScale',
            'psiPhaseOffset',
            'psiUseAnisotropicCompliance',
            'psiUseAnisotropicStructuralObjective',
            'psiComplianceLossWeight',
            'psiComplianceMaterial',
            'psiComplianceDensityMode',
            'psiAnisotropicFE',
            'psiComplianceDensityField',
            'psiInitialComplianceDensityField',
            'psiCompliancePenal',
            'psiComplianceDensityFloor',
            'psiComplianceReference',
            'psiComplianceValue',
            'psiInitialCompliance',
            'psiFinalCompliance',
            'psiComplianceGradientNorm',
            'psiComplianceTheta',
            'psiSingularityFailureLossWeight',
            'psiSingularityFailureLimit',
            'psiSingularityFailureCheckLimit',
            'psiSingularityFailureSoftmaxTau',
            'psiSingularityFailureSensitivityClip',
            'psiSingularityFailureLossValue',
            'psiSingularityFailureMax',
            'psiSingularityFailureLocalIndex',
            'psiSingularityFailureGradientNorm',
            'psiSingularityFailureLossTorch',
            'psiStrengthValue',
            'psiStrengthMaxFailureIndex',
            'psiStrengthFailureIndex',
            'psiStrengthResinFailureIndex',
            'psiStrengthLocalStress',
            'psiStrengthGradientNorm',
            'psiComplianceDensityGradientNorm',
            'psiJointOptimization',
            'psiJointDensityFieldTorch',
            'psiJointDensityVolumeFraction',
            'psiJointDensityVolumeLoss',
            'psiJointDensityVolumeLambda',
            'psiJointDensityLearningRate',
            'psiJointDensityVolumeLossWeight',
            'psiJointDensityVolumeWarmupEpochs',
            'psiJointDensityVolumeLossTolerance',
            'psiJointDensityVolumeCheckTolerance',
            'psiLastStrengthResult',
            'psiSingularityElementRadius',
            'psiSingularityElementKernelPower',
            'psiSingularityIndicatorSensitivityClip',
            'psiSingularityElementEr',
            'psiSingularityElementNu',
            'psiSingularityElementIndicator',
            'psiSingularityElementCount',
            'psiTrainingNodeMask',
            'psiTrainingEligibleNodeCount',
            'psiTrainingExcludedNodeCount',
            'psiSingularities',
            'psiBaseSingularities',
            'psiMirrorManualSingularities',
            'psiMirrorAxisInfo',
            'psiNet',
            'psiOptimizer',
            'psiScheduler',
            'psiInitialSingularities',
            'psiTrackedSingularities',
            'psiSingularityChargesTorch',
            'psiSingularityChargeLogitsParam',
            'psiFinalSingularityChargesTorch',
            'psiContinuousSingularityChargesTorch',
            'psiSingularityCoordsParam',
            'psiSingularityBoundaryMargin',
            'psiSingularityDensityVoidMargin',
            'psiSingularityDensityVoidClearanceSamples',
            'psiSingularityProjectionIterations',
            'psiOptimizeSingularityCoordinates',
            'psiOptimizeSingularityCharges',
            'psiSingularityAtan2CoreRadius',
            'psiSingularityMaterialProjectionOffsetFraction',
            'psiUseHardSingularityCharges',
            'psiSingularityChargeTernaryLossWeight',
            'psiSingularityChargeTernaryLossInitialWeight',
            'psiSingularityChargeInitialMagnitude',
            'psiSingularityChargeThreshold',
            'psiSingularitySeparationLossWeight',
            'psiSingularitySeparationMinDistance',
            'psiSingularitySeparationCheckMinDistance',
            'psiCurvatureLossWeight',
            'psiCurvatureCheckLimit'
        );

    #-----------------------------#
    def _initializeRuntimeState(self):
        self._initializeMaterialDensityState();
        self._initializePsiState();

    #-----------------------------#
    def computeNodeMaterialDensityField(self, densityField):
        densityField = np.asarray(densityField, dtype=float).reshape(-1);
        if(densityField.size != self.FE.numElems):
            raise ValueError('densityField size mismatch with FE.numElems.');

        nodeDensity = np.zeros((self.FE.nodeXY.shape[0],), dtype=float);
        for nodeIdx, elemList in enumerate(self.nodeToElem):
            if(len(elemList) == 0):
                nodeDensity[nodeIdx] = 0.0;
            else:
                elemIdx = np.asarray(elemList, dtype=int);
                nodeDensity[nodeIdx] = float(np.mean(densityField[elemIdx]));
        return np.clip(nodeDensity, 0.0, 1.0);

    #-----------------------------#
    def updateMaterialDensityStateFromElementDensity(self, densityField):
        densityField = self.clipDensityField(densityField);
        nodeDensity = self.computeNodeMaterialDensityField(densityField);
        self.density = densityField.copy();
        self.nodeStressDensityField = densityField.copy();
        self.nodeMaterialDensityField = nodeDensity;
        self.nodeMaterialDensityFieldTorch = torch.tensor(
            nodeDensity, device=self.device, dtype=torch.float32
        );
        return densityField;

    #-----------------------------#
    def getCurrentMaterialDensityField(self):
        densityField = getattr(self, 'nodeStressDensityField', None);
        if(densityField is None):
            densityField = getattr(self, 'density', None);
        if(densityField is None):
            return None;
        densityField = np.asarray(densityField, dtype=float).reshape(-1);
        if(densityField.size != self.FE.numElems):
            raise ValueError('densityField size mismatch with FE.numElems.');
        return self.clipDensityField(densityField);

    #-----------------------------#
    def clipDensityField(self, densityField):
        densityField = np.asarray(densityField, dtype=float).reshape(-1);
        if(densityField.size != self.FE.numElems):
            raise ValueError('densityField size mismatch with FE.numElems.');
        return np.clip(densityField.copy(), 0.0, 1.0);

    #-----------------------------#
    def sampleMaterialDensityAtPoints(self, points, densityField = None):
        pts = np.asarray(points, dtype=float).reshape(-1,2);
        if(pts.shape[0] == 0):
            return np.zeros((0,), dtype=float);
        if(densityField is None):
            densityField = self.getCurrentMaterialDensityField();
        else:
            densityField = np.asarray(densityField, dtype=float).reshape(-1);
        if(densityField is None):
            return np.ones((pts.shape[0],), dtype=float);
        if(densityField.size != self.FE.numElems):
            raise ValueError('densityField size mismatch with FE.numElems.');

        dx = float(self.FE.elemSize[0]);
        dy = float(self.FE.elemSize[1]);
        ix = np.floor((pts[:,0] - float(self.FE.bb_xmin))/max(dx, 1.0e-12)).astype(int);
        iy = np.floor((pts[:,1] - float(self.FE.bb_ymin))/max(dy, 1.0e-12)).astype(int);
        ix = np.clip(ix, 0, self.FE.nelx - 1);
        iy = np.clip(iy, 0, self.FE.nely - 1);
        densityGrid = densityField.reshape((self.FE.nelx, self.FE.nely));
        return np.clip(densityGrid[ix, iy], 0.0, 1.0);

    #-----------------------------#
    def sampleMaterialDensityAtPointsTorch(self, points, densityField = None):
        pts = points.detach().reshape(-1,2);
        if(pts.shape[0] == 0):
            return torch.zeros((0,), device=pts.device, dtype=pts.dtype);
        if(densityField is None):
            densityField = self.getCurrentMaterialDensityField();
        else:
            densityField = np.asarray(densityField, dtype=float).reshape(-1);
        if(densityField is None):
            return torch.ones((pts.shape[0],), device=pts.device, dtype=pts.dtype);
        if(densityField.size != self.FE.numElems):
            raise ValueError('densityField size mismatch with FE.numElems.');

        dx = float(self.FE.elemSize[0]);
        dy = float(self.FE.elemSize[1]);
        ix = torch.floor((pts[:,0] - float(self.FE.bb_xmin))/max(dx, 1.0e-12)).long();
        iy = torch.floor((pts[:,1] - float(self.FE.bb_ymin))/max(dy, 1.0e-12)).long();
        ix = torch.clamp(ix, min=0, max=self.FE.nelx - 1);
        iy = torch.clamp(iy, min=0, max=self.FE.nely - 1);
        densityTorch = torch.tensor(
            densityField.reshape((self.FE.nelx, self.FE.nely)),
            device=pts.device,
            dtype=pts.dtype
        );
        return torch.clamp(densityTorch[ix, iy], min=0.0, max=1.0);

    #-----------------------------#
    def buildDensityMaterialPointMask(self, points, densityThreshold = 0.3):
        threshold = max(0.0, float(densityThreshold));
        if(torch.is_tensor(points)):
            pts = points.detach().reshape(-1,2);
            if(threshold <= 0.0):
                return torch.ones((pts.shape[0],), device=pts.device, dtype=torch.bool);
            if(
                (pts.shape[0] == self.FE.nodeXY.shape[0])
                and (getattr(self, 'nodeMaterialDensityFieldTorch', None) is not None)
            ):
                densityValues = self.nodeMaterialDensityFieldTorch.to(
                    device=pts.device, dtype=pts.dtype
                );
            else:
                densityValues = self.sampleMaterialDensityAtPointsTorch(pts);
            return densityValues > threshold;

        pts = np.asarray(points, dtype=float).reshape(-1,2);
        if(threshold <= 0.0):
            return np.ones((pts.shape[0],), dtype=bool);
        if(
            (pts.shape[0] == self.FE.nodeXY.shape[0])
            and (getattr(self, 'nodeMaterialDensityField', None) is not None)
        ):
            densityValues = np.asarray(self.nodeMaterialDensityField, dtype=float).reshape(-1);
        else:
            densityValues = self.sampleMaterialDensityAtPoints(pts);
        return densityValues > threshold;

    #-----------------------------#
    def buildDensityMaterialClearancePointMask(self, points, densityThreshold = 0.3,
                                               margin = 0.0):
        materialMask = self.buildDensityMaterialPointMask(
            points,
            densityThreshold=densityThreshold
        );
        margin = max(0.0, float(margin));
        threshold = max(0.0, float(densityThreshold));
        if(margin <= 0.0 or threshold <= 0.0):
            return materialMask;

        numDirections = max(
            8,
            int(getattr(self, 'psiSingularityDensityVoidClearanceSamples', 16))
        );
        angles = np.linspace(0.0, 2.0*np.pi, numDirections, endpoint=False);
        radii = np.array([0.5*margin, margin], dtype=float);
        offsetsNP = [];
        for radius in radii:
            offsetsNP.extend([
                [float(radius*np.cos(angle)), float(radius*np.sin(angle))]
                for angle in angles
            ]);
        offsetsNP = np.asarray(offsetsNP, dtype=float).reshape(-1, 2);

        if(torch.is_tensor(points)):
            pts = points.detach().reshape(-1, 2);
            if(pts.shape[0] == 0):
                return materialMask;
            offsets = torch.tensor(offsetsNP, device=pts.device, dtype=pts.dtype);
            samples = pts[:, None, :] + offsets[None, :, :];
            sampleMask = self.buildDensityMaterialPointMask(
                samples.reshape(-1, 2),
                densityThreshold=threshold
            ).reshape(pts.shape[0], offsets.shape[0]);
            if(not torch.is_tensor(materialMask)):
                materialMask = torch.tensor(
                    materialMask, device=pts.device, dtype=torch.bool
                );
            if(not torch.is_tensor(sampleMask)):
                sampleMask = torch.tensor(
                    sampleMask, device=pts.device, dtype=torch.bool
                );
            return torch.logical_and(materialMask, torch.all(sampleMask, dim=1));

        pts = np.asarray(points, dtype=float).reshape(-1, 2);
        if(pts.shape[0] == 0):
            return materialMask;
        samples = pts[:, None, :] + offsetsNP[None, :, :];
        sampleMask = self.buildDensityMaterialPointMask(
            samples.reshape(-1, 2),
            densityThreshold=threshold
        ).reshape(pts.shape[0], offsetsNP.shape[0]);
        return np.logical_and(
            np.asarray(materialMask, dtype=bool).reshape(-1),
            np.all(sampleMask, axis=1)
        );

    #-----------------------------#
    def buildMaterialPointMask(self, points, excludeDensityVoids = False,
                               densityThreshold = 0.3):
        if(bool(excludeDensityVoids)):
            return self.buildDensityMaterialPointMask(
                points, densityThreshold=densityThreshold
            );
        if(torch.is_tensor(points)):
            return torch.ones(
                (points.reshape(-1, 2).shape[0],), device=points.device, dtype=torch.bool
            );
        return np.ones((np.asarray(points, dtype=float).reshape(-1, 2).shape[0],), dtype=bool);

    def projectDensity(self, x):
        projection = dict(getattr(self, 'densityProjection', {}) or {});
        if(bool(projection.get('isOn', False))):
            beta = float(projection.get('sharpness', 16.0));
            eta = float(projection.get('threshold', 0.5));
            if((not np.isfinite(beta)) or beta <= 0.0):
                raise ValueError('densityProjection sharpness must be positive.');
            if(not np.isfinite(eta)):
                raise ValueError('densityProjection threshold must be finite.');
            return torch.sigmoid(beta*(x - eta));
        return torch.sigmoid(x);

    #-----------------------------#
    def inverseProjectDensityScalar(self, targetDensity, eps = 1.0e-6):
        targetDensity = float(np.clip(float(targetDensity), eps, 1.0 - eps));
        logit = float(np.log(targetDensity/(1.0 - targetDensity)));
        projection = dict(getattr(self, 'densityProjection', {}) or {});
        if(bool(projection.get('isOn', False))):
            beta = float(projection.get('sharpness', 16.0));
            eta = float(projection.get('threshold', 0.5));
            if((not np.isfinite(beta)) or beta <= 0.0):
                raise ValueError('densityProjection sharpness must be positive.');
            if(not np.isfinite(eta)):
                raise ValueError('densityProjection threshold must be finite.');
            return float(eta + logit/beta);
        return logit;

    #-----------------------------#
    def initializeTopNetUniformDensity(self, targetDensity = None, eps = 1.0e-6):
        if(getattr(self, 'topNet', None) is None):
            return None;
        if(targetDensity is None):
            targetDensity = float(self.desiredVolumeFraction);
        projectedTarget = float(np.clip(float(targetDensity), eps, 1.0 - eps));
        rawTarget = self.inverseProjectDensityScalar(
            projectedTarget,
            eps=eps
        );
        finalLayer = self.topNet.layers[-1];
        with torch.no_grad():
            finalLayer.weight.zero_();
            finalLayer.bias.fill_(rawTarget);
        return projectedTarget;

    #-----------------------------#
    def computeCurrentTopologyDensityTensor(self):
        if(getattr(self, 'topNet', None) is None):
            raise ValueError('Joint optimization requires an active topNet.');
        xDensity = self.applyTopologySymmetry(self.xy);
        densityTensor = torch.flatten(self.topNet(xDensity)).to(self.device);
        densityTensor = self.projectDensity(densityTensor);
        densityTensor = torch.clamp(densityTensor, min=0.0, max=1.0);
        return densityTensor;

    #-----------------------------#
    def updateJointDensityStateFromTensor(self, densityTensor):
        densityNP = densityTensor.detach().cpu().numpy().reshape(-1);
        densityNP = self.updateMaterialDensityStateFromElementDensity(densityNP);
        self.psiComplianceDensityField = densityNP.copy();
        self.psiJointDensityFieldTorch = densityTensor;
        self.psiJointDensityVolumeFraction = float(np.mean(densityNP));
        return densityNP;

    #-----------------------------#
    def evaluateTopologyDensityForPostProcessing(self, points):
        if(getattr(self, 'topNet', None) is None):
            raise ValueError('Post-processing density evaluation requires an active topNet.');
        wasTraining = bool(self.topNet.training);
        try:
            self.topNet.eval();
            with torch.no_grad():
                points = torch.as_tensor(
                    points,
                    device=self.device,
                    dtype=self.xy.dtype
                ).reshape(-1, 2);
                xDensity = self.applyTopologySymmetry(points);
                densityTensor = torch.flatten(
                    self.projectDensity(self.topNet(xDensity))
                );
            return densityTensor;
        finally:
            self.topNet.train(wasTraining);

    #-----------------------------#
    def buildResultArrays(self, refinement = 10):
        """Final data for redrawing the toolpaths with the extraction of paper Sec. 2.2.

        psi[i, j] and rho[i, j] are node values at (x, y) = (i, j)*elemSize/refinement,
        i.e. on a 0.1 mm grid for 1 mm elements. singularities holds x, y and the local
        failure index of each active singularity.
        """
        nx = int(refinement)*int(self.FE.nelx);
        ny = int(refinement)*int(self.FE.nely);
        x = np.linspace(float(self.FE.bb_xmin), float(self.FE.bb_xmax), nx + 1);
        y = np.linspace(float(self.FE.bb_ymin), float(self.FE.bb_ymax), ny + 1);
        gridX, gridY = np.meshgrid(x, y, indexing='ij');
        points = np.stack((gridX.reshape(-1), gridY.reshape(-1)), axis=1);
        pointsTorch = torch.tensor(points, device=self.device, dtype=torch.float32);
        with torch.no_grad():
            psi = self.computePsiValue(
                pointsTorch,
                enforceSymmetry=bool(getattr(self, 'psiEnforceSymmetry', False))
            );
        if(bool(getattr(self, 'psiJointOptimization', False))):
            rho = self.evaluateTopologyDensityForPostProcessing(pointsTorch).cpu().numpy();
        else:
            rho = self.sampleMaterialDensityAtPoints(
                points,
                densityField=getattr(self, 'psiComplianceDensityField', None)
            );

        # The local failure index follows the same candidate order as the tracked list.
        localIndex = getattr(self, 'psiSingularityFailureLocalIndex', None);
        gamma = np.asarray([] if localIndex is None else localIndex, dtype=float).reshape(-1);
        singularities = [
            [s['x'], s['y'], gamma[k] if k < gamma.size else np.nan]
            for k, s in enumerate(getattr(self, 'psiTrackedSingularities', None) or [])
            if bool(s.get('active', False))
        ];
        return {
            'psi': psi.cpu().numpy().astype(float).reshape(nx + 1, ny + 1),
            'rho': np.asarray(rho, dtype=float).reshape(nx + 1, ny + 1),
            'singularities': np.asarray(singularities, dtype=float).reshape(-1, 3),
        };

    #-----------------------------#
    def preparePsiInput(self, x, enforceSymmetry = False):
        return self.applySymmetry(x) if(enforceSymmetry) else x;

    #-----------------------------#
    def buildPsiSingularities(self, psiSettings):
        useSingularityTerm = bool(psiSettings.get('useSingularityTerm', False));
        if(not useSingularityTerm):
            return [];

        pointSingularities = build_point_singularities_from_config(
            self, psiSettings, value_key='q', default_value=1.0
        );
        return expand_manual_singularity_mirrors(
            self,
            pointSingularities,
            value_key='q',
            source='manual'
        );

    #-----------------------------#
    def initializePsiSingularityParameters(self, psiSettings):
        self.psiMirrorAxisInfo = get_manual_singularity_mirror_axis_info(self);
        self.psiMirrorManualSingularities = self.psiMirrorAxisInfo is not None;
        expandedSingularities = list(getattr(self, 'psiSingularities', []));
        self.psiBaseSingularities = [
            dict(s) for s in expandedSingularities
            if not bool(s.get('is_mirror', False))
        ];
        self.psiInitialSingularities = list(expandedSingularities);
        self.psiOptimizeSingularityCoordinates = bool(
            psiSettings.get('optimizeSingularityCoordinates', True)
        );
        self.psiOptimizeSingularityCharges = bool(
            psiSettings.get(
                'optimizeSingularityCharges',
                psiSettings.get('optimizeSingularitySigns', True)
            )
        );
        self.psiUseHardSingularityCharges = False;
        self.psiSingularityChargeInitialMagnitude = min(
            1.0 - 1.0e-6,
            max(
                1.0e-6,
                float(psiSettings.get('singularityChargeInitialMagnitude', 0.9))
            )
        );
        self.psiSingularityChargeThreshold = min(
            1.0,
            max(0.0, float(psiSettings.get('singularityChargeThreshold', 0.0)))
        );
        if(self.psiOptimizeSingularityCharges):
            self.psiSingularityChargeTernaryLossWeight = max(
                0.0,
                float(
                    psiSettings.get(
                        'singularityChargeTernaryLossWeight',
                        psiSettings.get('singularityChargeBinaryLossWeight', 0.0)
                    )
                )
            );
            self.psiSingularityChargeTernaryLossInitialWeight = max(
                0.0,
                float(
                    psiSettings.get(
                        'singularityChargeTernaryLossInitialWeight',
                        psiSettings.get(
                            'singularityChargeBinaryLossInitialWeight',
                            self.psiSingularityChargeTernaryLossWeight
                        )
                    )
                )
            );
        else:
            self.psiSingularityChargeTernaryLossWeight = 0.0;
            self.psiSingularityChargeTernaryLossInitialWeight = 0.0;
        self.psiSingularitySeparationLossWeight = max(
            0.0,
            float(psiSettings.get('singularitySeparationLossWeight', 0.0))
        );
        self.psiSingularitySeparationMinDistance = max(
            0.0,
            float(psiSettings.get('singularitySeparationMinDistance', 0.0))
        );
        self.psiSingularitySeparationCheckMinDistance = max(
            0.0,
            float(
                psiSettings.get(
                    'singularitySeparationCheckMinDistance',
                    self.psiSingularitySeparationMinDistance
                )
            )
        );
        self.psiSingularityBoundaryMargin = max(
            0.0,
            float(psiSettings.get('singularityBoundaryMargin', 0.0))
        );
        self.psiSingularityDensityVoidMargin = max(
            0.0,
            float(
                psiSettings.get(
                    'singularityDensityVoidMargin',
                    self.psiSingularityBoundaryMargin
                )
            )
        );
        self.psiSingularityAvoidDensityVoids = bool(
            psiSettings.get(
                'singularityAvoidDensityVoids',
                getattr(self, 'psiExcludeDensityVoids', False)
            )
        );
        self.psiSingularityDensityVoidThreshold = max(
            0.0,
            float(
                psiSettings.get(
                    'singularityDensityVoidThreshold',
                    0.1
                )
            )
        );
        self.psiSingularityDensityVoidClearanceSamples = max(
            8,
            int(psiSettings.get('singularityDensityVoidClearanceSamples', 16))
        );
        self.psiSingularityProjectionIterations = max(
            1,
            int(psiSettings.get('singularityProjectionIterations', 4))
        );
        defaultCoreRadius = 1.0e-2*float(np.min(np.asarray(self.FE.elemSize, dtype=float)));
        self.psiSingularityAtan2CoreRadius = max(
            0.0,
            float(psiSettings.get('singularityAtan2CoreRadius', defaultCoreRadius))
        );
        self.psiSingularityMaterialProjectionOffsetFraction = max(
            0.0,
            min(
                0.45,
                float(psiSettings.get('singularityMaterialProjectionOffsetFraction', 0.17320508075688773))
            )
        );
        self.psiSingularityAxisOptimizationMargin = float(
            psiSettings.get('singularityAxisOptimizationMargin', 0.0)
        );
        if(len(self.psiBaseSingularities) == 0):
            self.psiSingularityChargesTorch = torch.zeros((0,), device=self.device, dtype=torch.float32);
            self.psiSingularityChargeLogitsParam = None;
            self.psiSingularityCoordsParam = None;
            self.psiFinalSingularityChargesTorch = None;
            self.psiContinuousSingularityChargesTorch = None;
            self.psiInitialSingularities = [];
            self.psiSingularities = [];
            self.psiTrackedSingularities = [];
            return;

        initCoords = np.array(
            [[s['x'], s['y']] for s in self.psiBaseSingularities], dtype=np.float32
        );
        charges = np.array([s['q'] for s in self.psiBaseSingularities], dtype=np.float32);
        chargeSigns = np.where(charges < 0.0, -1.0, 1.0).astype(np.float32);
        chargeInitMagnitude = float(self.psiSingularityChargeInitialMagnitude);
        chargeInit = chargeSigns*chargeInitMagnitude;
        if(not self.psiOptimizeSingularityCharges):
            chargeInit = np.clip(charges, -1.0, 1.0).astype(np.float32);
        chargeM = np.clip((1.0 - chargeInit)/2.0, 1.0e-6, 1.0 - 1.0e-6);
        chargeLogits = np.log(chargeM/(1.0 - chargeM)).astype(np.float32);
        self.psiSingularityChargesTorch = torch.tensor(
            charges, device=self.device, dtype=torch.float32
        );
        self.psiSingularityChargeLogitsParam = torch.nn.Parameter(
            torch.tensor(chargeLogits, device=self.device, dtype=torch.float32),
            requires_grad=self.psiOptimizeSingularityCharges
        );
        self.psiSingularityCoordsParam = torch.nn.Parameter(
            torch.tensor(initCoords, device=self.device, dtype=torch.float32),
            requires_grad=self.psiOptimizeSingularityCoordinates
        );
        self.psiFinalSingularityChargesTorch = None;
        self.psiContinuousSingularityChargesTorch = None;
        self.projectPsiSingularityCoordinates_(force=True);
        self.psiInitialSingularities = self.getCurrentPsiSingularities();
        self.psiSingularities = self.getCurrentPsiSingularities();
        self.psiTrackedSingularities = list(self.psiSingularities);

    #-----------------------------#
    def getPsiSingularityCoordinateBounds(self, device = None, dtype = None):
        if(device is None):
            device = self.device;
        if(dtype is None):
            dtype = torch.float32;

        margin = float(getattr(self, 'psiSingularityBoundaryMargin', 0.0));
        xMin = float(self.FE.bb_xmin) + margin;
        xMax = float(self.FE.bb_xmax) - margin;
        yMin = float(self.FE.bb_ymin) + margin;
        yMax = float(self.FE.bb_ymax) - margin;

        if(xMin > xMax):
            xMid = 0.5*(float(self.FE.bb_xmin) + float(self.FE.bb_xmax));
            xMin = xMid;
            xMax = xMid;
        if(yMin > yMax):
            yMid = 0.5*(float(self.FE.bb_ymin) + float(self.FE.bb_ymax));
            yMin = yMid;
            yMax = yMid;

        globalLower = torch.tensor([xMin, yMin], device=device, dtype=dtype);
        globalUpper = torch.tensor([xMax, yMax], device=device, dtype=dtype);
        self.psiSingularityGlobalLowerBoundTorch = globalLower;
        self.psiSingularityGlobalUpperBoundTorch = globalUpper;

        axisInfo = getattr(self, 'psiMirrorAxisInfo', None);
        if(axisInfo is not None):
            axisMargin = float(getattr(self, 'psiSingularityAxisOptimizationMargin', 0.0));
            if(axisInfo['kind'] == 'vertical'):
                xMin = max(float(axisInfo['coord']) + axisMargin, float(self.FE.bb_xmin));
            else:
                yMin = max(float(axisInfo['coord']) + axisMargin, float(self.FE.bb_ymin));
            if(xMin > xMax):
                raise ValueError('No feasible x-range remains for psi singularity optimization.');
            if(yMin > yMax):
                raise ValueError('No feasible y-range remains for psi singularity optimization.');

        lower = torch.tensor([xMin, yMin], device=device, dtype=dtype);
        upper = torch.tensor([xMax, yMax], device=device, dtype=dtype);
        return lower, upper;

    #-----------------------------#
    def clampPsiSingularityCoordinatesToBounds(self, coords, lower = None, upper = None):
        if(lower is None or upper is None):
            lower, upper = self.getPsiSingularityCoordinateBounds(
                device=coords.device, dtype=coords.dtype
            );
        return torch.max(torch.min(coords, upper.view(1,2)), lower.view(1,2));

    #-----------------------------#
    def buildPsiSingularityCandidateClearanceMask(self, candidates, lower, upper):
        mask = torch.ones((candidates.shape[0],), device=candidates.device, dtype=torch.bool);
        mask = torch.logical_and(
            mask,
            torch.all(candidates >= lower.view(1, 2), dim=1)
        );
        mask = torch.logical_and(
            mask,
            torch.all(candidates <= upper.view(1, 2), dim=1)
        );
        return mask;

    #-----------------------------#
    def projectPsiSingularityCoordinatesToDensityMaterial(self, coords, lower = None,
                                                          upper = None):
        if(not bool(getattr(self, 'psiSingularityAvoidDensityVoids', False))):
            return coords;
        threshold = max(
            0.0,
            float(
                getattr(
                    self,
                    'psiSingularityDensityVoidThreshold',
                    getattr(self, 'psiDensityVoidThreshold', 0.3)
                )
            )
        );
        if(threshold <= 0.0):
            return coords;

        densityClearanceMargin = max(
            0.0,
            float(getattr(self, 'psiSingularityDensityVoidMargin', 0.0))
        );
        densityMask = self.buildDensityMaterialClearancePointMask(
            coords,
            densityThreshold=threshold,
            margin=densityClearanceMargin
        );
        if(not torch.is_tensor(densityMask)):
            densityMask = torch.tensor(
                densityMask, device=coords.device, dtype=torch.bool
            );
        if(torch.count_nonzero(torch.logical_not(densityMask)).item() == 0):
            return coords;

        densityField = self.getCurrentMaterialDensityField();
        if(densityField is None):
            return coords;
        densityField = np.asarray(densityField, dtype=float).reshape(-1);
        if(densityField.size != self.FE.numElems):
            raise ValueError('densityField size mismatch with FE.numElems.');

        materialElemMask = densityField > threshold;
        if(np.count_nonzero(materialElemMask) == 0):
            raise NoFeasiblePsiSingularityMaterialError(
                'No feasible psi singularity coordinates remain in the density material '
                'domain. Lower singularityDensityVoidThreshold or increase the topology '
                'volume fraction.'
            );

        candidatePoints = np.asarray(self.FE.elemCenters, dtype=float).reshape(-1, 2);
        elemSize = np.asarray(self.FE.elemSize, dtype=float).reshape(-1);
        dx = float(elemSize[0]);
        dy = float(elemSize[1] if(elemSize.size > 1) else elemSize[0]);
        offsetFraction = float(
            getattr(
                self,
                'psiSingularityMaterialProjectionOffsetFraction',
                0.17320508075688773
            )
        );
        offset = np.array(
            [offsetFraction*dx, -0.6454972243679028*offsetFraction*dy],
            dtype=float
        );
        candidatePoints = candidatePoints + offset.reshape(1, 2);
        candidatePoints = candidatePoints[materialElemMask, :];
        candidates = torch.tensor(
            candidatePoints,
            device=coords.device,
            dtype=coords.dtype
        );
        if(lower is None or upper is None):
            lower, upper = self.getPsiSingularityCoordinateBounds(
                device=coords.device, dtype=coords.dtype
            );
        candidateMask = self.buildPsiSingularityCandidateClearanceMask(
            candidates, lower, upper
        );
        densityCandidateMask = self.buildDensityMaterialClearancePointMask(
            candidates,
            densityThreshold=threshold,
            margin=densityClearanceMargin
        );
        if(not torch.is_tensor(densityCandidateMask)):
            densityCandidateMask = torch.tensor(
                densityCandidateMask, device=candidates.device, dtype=torch.bool
            );
        candidateMask = torch.logical_and(candidateMask, densityCandidateMask);
        if(torch.count_nonzero(candidateMask).item() == 0):
            raise NoFeasiblePsiSingularityMaterialError(
                'No feasible psi singularity material candidates satisfy the density, '
                'density-void and boundary clearances. Lower '
                'singularityDensityVoidThreshold/singularityDensityVoidMargin, move the '
                'initial singularities, or increase the topology volume fraction.'
            );
        feasibleCandidates = candidates[candidateMask, :];

        invalidIdx = torch.nonzero(torch.logical_not(densityMask), as_tuple=False).view(-1);
        diff = coords[invalidIdx, None, :] - feasibleCandidates[None, :, :];
        distSq = torch.sum(diff*diff, dim=2);
        updated = coords.clone();
        assigned = [];
        keepMask = densityMask;
        if(torch.count_nonzero(keepMask).item() > 0):
            assigned.append(coords[keepMask, :]);
        minSep = max(
            0.0,
            float(getattr(self, 'psiSingularitySeparationMinDistance', 0.0))
        );
        usedCandidate = torch.zeros(
            (feasibleCandidates.shape[0],),
            device=coords.device,
            dtype=torch.bool
        );
        order = torch.argsort(torch.min(distSq, dim=1).values);
        for localOrderIdx in order.detach().cpu().numpy().astype(int).tolist():
            pointIdx = int(invalidIdx[localOrderIdx].detach().cpu().item());
            candidateOrder = torch.argsort(distSq[localOrderIdx, :]);
            chosen = None;
            for candIdx in candidateOrder.detach().cpu().numpy().astype(int).tolist():
                if(bool(usedCandidate[candIdx].detach().cpu().item())):
                    continue;
                candidate = feasibleCandidates[candIdx:candIdx + 1, :];
                if(len(assigned) > 0 and minSep > 0.0):
                    occupied = torch.cat(assigned, dim=0);
                    sep = torch.linalg.norm(occupied - candidate, dim=1);
                    if(torch.any(sep < (minSep - 1.0e-8)).detach().cpu().item()):
                        continue;
                chosen = int(candIdx);
                break;
            if(chosen is None):
                for candIdx in candidateOrder.detach().cpu().numpy().astype(int).tolist():
                    if(not bool(usedCandidate[candIdx].detach().cpu().item())):
                        chosen = int(candIdx);
                        break;
            if(chosen is None):
                chosen = int(candidateOrder[0].detach().cpu().item());
            updated[pointIdx, :] = feasibleCandidates[chosen, :];
            usedCandidate[chosen] = True;
            assigned.append(updated[pointIdx:pointIdx + 1, :]);
        return updated;

    #-----------------------------#
    def validatePsiSingularityDensityMaterial(self, coords):
        if(not bool(getattr(self, 'psiSingularityAvoidDensityVoids', False))):
            return;
        threshold = max(
            0.0,
            float(
                getattr(
                    self,
                    'psiSingularityDensityVoidThreshold',
                    getattr(self, 'psiDensityVoidThreshold', 0.3)
                )
            )
        );
        if(threshold <= 0.0):
            return;
        densityClearanceMargin = max(
            0.0,
            float(getattr(self, 'psiSingularityDensityVoidMargin', 0.0))
        );
        materialMask = self.buildDensityMaterialClearancePointMask(
            coords,
            densityThreshold=threshold,
            margin=densityClearanceMargin
        );
        if(not torch.is_tensor(materialMask)):
            materialMask = torch.tensor(
                materialMask, device=coords.device, dtype=torch.bool
            );
        if(torch.count_nonzero(torch.logical_not(materialMask)).item() > 0):
            raise NoFeasiblePsiSingularityMaterialError(
                'No feasible psi singularity coordinate projection found inside '
                'the topology material domain with the requested density-void clearance. '
                'Lower singularityDensityVoidThreshold/singularityDensityVoidMargin, '
                'move the initial singularities, or increase the topology volume fraction.'
            );

    #-----------------------------#
    def projectPsiSingularityCoordinates_(self, force = False):
        if(
            (getattr(self, 'psiSingularityCoordsParam', None) is None)
            or (
                (not bool(force))
                and (not bool(getattr(self, 'psiOptimizeSingularityCoordinates', False)))
            )
        ):
            return;

        with torch.no_grad():
            lower, upper = self.getPsiSingularityCoordinateBounds(
                device=self.psiSingularityCoordsParam.device,
                dtype=self.psiSingularityCoordsParam.dtype
            );
            coords = self.psiSingularityCoordsParam.data;
            numIterations = int(getattr(self, 'psiSingularityProjectionIterations', 4));
            for _ in range(max(1, numIterations)):
                coords = self.clampPsiSingularityCoordinatesToBounds(coords, lower, upper);
                coords = self.projectPsiSingularityCoordinatesToDensityMaterial(
                    coords, lower=lower, upper=upper
                );
            coords = self.clampPsiSingularityCoordinatesToBounds(coords, lower, upper);
            coords = self.projectPsiSingularityCoordinatesToDensityMaterial(
                coords, lower=lower, upper=upper
            );
            self.validatePsiSingularityDensityMaterial(coords);
            self.psiSingularityCoordsParam.data.copy_(coords);

    #-----------------------------#
    def hasTrainablePsiSingularityCoordinates(self):
        coords = getattr(self, 'psiSingularityCoordsParam', None);
        return (
            bool(getattr(self, 'psiOptimizeSingularityCoordinates', False))
            and (coords is not None)
            and (coords.shape[0] > 0)
        );

    #-----------------------------#
    def hasTrainablePsiSingularityCharges(self):
        chargeLogits = getattr(self, 'psiSingularityChargeLogitsParam', None);
        return (
            bool(getattr(self, 'psiOptimizeSingularityCharges', False))
            and (chargeLogits is not None)
            and (chargeLogits.shape[0] > 0)
        );

    #-----------------------------#
    def getCurrentPsiBaseSingularityCharges(self, device = None, dtype = None):
        fixedCharges = getattr(self, 'psiSingularityChargesTorch', None);
        chargeLogits = getattr(self, 'psiSingularityChargeLogitsParam', None);
        if(fixedCharges is None):
            charges = torch.zeros((0,), device=self.device, dtype=torch.float32);
        elif(
            bool(getattr(self, 'psiUseHardSingularityCharges', False))
            and (getattr(self, 'psiFinalSingularityChargesTorch', None) is not None)
        ):
            charges = self.psiFinalSingularityChargesTorch;
        elif(
            bool(getattr(self, 'psiOptimizeSingularityCharges', False))
            and (chargeLogits is not None)
        ):
            charges = 1.0 - 2.0*torch.sigmoid(chargeLogits);
        else:
            charges = fixedCharges;

        if(device is not None):
            charges = charges.to(device=device);
        if(dtype is not None):
            charges = charges.to(dtype=dtype);
        return charges;

    #-----------------------------#
    def finalizePsiSingularityCharges_(self):
        if(getattr(self, 'psiSingularityChargeLogitsParam', None) is None):
            return;
        with torch.no_grad():
            continuousCharges = (
                1.0 - 2.0*torch.sigmoid(self.psiSingularityChargeLogitsParam)
            ).detach();
            threshold = min(
                1.0,
                max(0.0, float(getattr(self, 'psiSingularityChargeThreshold', 0.0)))
            );
            hardCharges = torch.zeros_like(continuousCharges);
            hardCharges = torch.where(
                continuousCharges >= threshold,
                torch.ones_like(continuousCharges),
                hardCharges
            );
            negativeMask = (
                continuousCharges < 0.0
                if(threshold <= 0.0)
                else continuousCharges <= -threshold
            );
            hardCharges = torch.where(
                negativeMask,
                -torch.ones_like(continuousCharges),
                hardCharges
            );
            self.psiContinuousSingularityChargesTorch = continuousCharges.clone();
            self.psiFinalSingularityChargesTorch = hardCharges.clone();
            self.psiUseHardSingularityCharges = True;

    #-----------------------------#
    def finalizePsiNoFeasibleMaterialStop_(self):
        self.finalizePsiSingularityCharges_();
        hardCharges = self.getCurrentPsiBaseSingularityCharges(
            device=self.device,
            dtype=torch.float32
        ).detach().cpu().numpy().tolist();
        threshold = float(getattr(self, 'psiSingularityChargeThreshold', 0.0));
        print(
            'Psi controlled stop: no feasible material candidate remains for '
            'the requested singularity clearance. Restored the pre-step '
            f'optimizer state, projected q with threshold {threshold:.6g} to '
            f'{{-1, 0, +1}} (q={hardCharges}), and finalized the optimization.'
        );

    #-----------------------------#
    def evaluateProjectedPsiSingularityFailureStopValue(
            self, enforceSymmetry = False, eps = 1.0e-8):
        if(
            (not bool(getattr(self, 'psiOptimizeSingularityCharges', False)))
            or (getattr(self, 'psiSingularityChargeLogitsParam', None) is None)
        ):
            stopValue, _ = self.computePsiSingularityFailureStopValue();
            return float(stopValue);

        savedHardFlag = bool(
            getattr(self, 'psiUseHardSingularityCharges', False)
        );
        savedFinalCharges = getattr(
            self, 'psiFinalSingularityChargesTorch', None
        );
        savedContinuousCharges = getattr(
            self, 'psiContinuousSingularityChargesTorch', None
        );
        strengthStateNames = (
            'psiStrengthValue',
            'psiStrengthMaxFailureIndex',
            'psiSingularityFailureLossValue',
            'psiSingularityFailureMax',
            'psiSingularityFailureLocalIndex',
            'psiStrengthFailureIndex',
            'psiStrengthLocalStress',
            'psiComplianceValue',
            'psiLastStrengthResult',
            'psiStrengthResinFailureIndex',
            'psiStrengthMaxFailureElement',
            'psiStrengthMaxFailureSingularityIndicator',
            'psiStrengthMaxFailureIsSingularity',
            'psiSingularityElementIndicator',
            'psiSingularityElementCount',
        );
        missingState = object();
        cachedStrengthState = {};
        for attrName in strengthStateNames:
            if(hasattr(self, attrName)):
                cachedStrengthState[attrName] = copy.deepcopy(
                    getattr(self, attrName)
                );
            else:
                cachedStrengthState[attrName] = missingState;

        try:
            self.finalizePsiSingularityCharges_();
            hardStrengthResult = self.evaluateCurrentPsiSingularityFailure(
                enforceSymmetry=enforceSymmetry,
                eps=eps
            );
            if(hardStrengthResult is None):
                return float('nan');
            hardStopValue, _ = self.computePsiSingularityFailureStopValue();
            return float(hardStopValue);
        finally:
            self.psiUseHardSingularityCharges = savedHardFlag;
            self.psiFinalSingularityChargesTorch = savedFinalCharges;
            self.psiContinuousSingularityChargesTorch = savedContinuousCharges;
            for attrName, attrValue in cachedStrengthState.items():
                if(attrValue is missingState):
                    if(hasattr(self, attrName)):
                        delattr(self, attrName);
                else:
                    setattr(self, attrName, attrValue);

    #-----------------------------#
    def getCurrentPsiBaseSingularityActivations(self, device = None, dtype = None):
        numWeights = 0;
        charges = getattr(self, 'psiSingularityChargesTorch', None);
        if(charges is not None):
            numWeights = int(charges.shape[0]);
        weights = torch.ones((numWeights,), device=self.device, dtype=torch.float32);

        if(device is not None):
            weights = weights.to(device=device);
        if(dtype is not None):
            weights = weights.to(dtype=dtype);
        return weights;

    #-----------------------------#
    def isPsiSingularityActive(self, singularity):
        chargeThreshold = (
            float(getattr(self, 'psiSingularityChargeThreshold', 0.0))
            if bool(getattr(self, 'psiOptimizeSingularityCharges', False))
            else 1.0e-8
        );
        return abs(float(singularity.get('q', 0.0))) > chargeThreshold;

    #-----------------------------#
    def getActivePsiSingularitiesFromList(self, singularities):
        return [
            dict(s) for s in ([] if singularities is None else list(singularities))
            if self.isPsiSingularityActive(s)
        ];

    #-----------------------------#
    def computeActivePsiSingularityCount(self):
        _coords, charges, _weights = self.getCurrentPsiBaseSingularityTensors(
            device=self.device,
            dtype=torch.float32
        );
        chargesNP = charges.detach().cpu().numpy().reshape(-1);
        threshold = (
            float(getattr(self, 'psiSingularityChargeThreshold', 0.0))
            if bool(getattr(self, 'psiOptimizeSingularityCharges', False))
            else 1.0e-8
        );
        return int(np.count_nonzero(np.abs(chargesNP) > threshold));

    #-----------------------------#
    def computeActivePsiSingularityMinDistance(self):
        coords, charges, _weights = self.getCurrentPsiBaseSingularityTensors(
            device=self.device,
            dtype=torch.float32
        );
        if(coords.shape[0] <= 1):
            return np.nan;

        coordsNP = coords.detach().cpu().numpy().reshape(-1, 2);
        chargesNP = charges.detach().cpu().numpy().reshape(-1);
        chargeThreshold = (
            float(getattr(self, 'psiSingularityChargeThreshold', 0.0))
            if bool(getattr(self, 'psiOptimizeSingularityCharges', False))
            else 1.0e-8
        );
        activeCoords = coordsNP[np.abs(chargesNP) > chargeThreshold, :];
        if(activeCoords.shape[0] <= 1):
            return np.nan;

        pairDiff = activeCoords[:, None, :] - activeCoords[None, :, :];
        pairDistance = np.sqrt(np.sum(pairDiff*pairDiff, axis=2));
        pairMask = np.triu(
            np.ones(pairDistance.shape, dtype=bool),
            k=1
        );
        finitePairDistance = pairDistance[
            pairMask & np.isfinite(pairDistance)
        ];
        if(finitePairDistance.size == 0):
            return np.nan;
        return float(np.min(finitePairDistance));

    #-----------------------------#
    def computePsiSingularityFailureStopValue(self):
        localIndex = getattr(self, 'psiSingularityFailureLocalIndex', None);
        if(localIndex is None):
            fallback = float(getattr(self, 'psiSingularityFailureMax', np.inf));
            return fallback, np.zeros((0,), dtype=float);
        localIndex = np.asarray(localIndex, dtype=float).reshape(-1);
        _coords, charges, _weights = self.getCurrentPsiSingularityTensors(
            device=self.device,
            dtype=torch.float32
        );
        chargesNP = charges.detach().cpu().numpy().reshape(-1);
        if(chargesNP.size != localIndex.size):
            active = np.ones_like(localIndex, dtype=bool);
        else:
            threshold = (
                float(getattr(self, 'psiSingularityChargeThreshold', 0.0))
                if bool(getattr(self, 'psiOptimizeSingularityCharges', False))
                else 1.0e-8
            );
            active = np.abs(chargesNP) > threshold;
        finiteActive = active & np.isfinite(localIndex);
        if(not np.any(finiteActive)):
            return 0.0, localIndex;
        return float(np.max(localIndex[finiteActive])), localIndex;

    #-----------------------------#
    def shouldCheckPsiAdaptiveConstraintWeights(self, epoch,
                                                startEpoch = 300,
                                                interval = 50,
                                                increment = 0.5):
        epoch = int(epoch);
        startEpoch = max(0, int(startEpoch));
        interval = max(1, int(interval));
        increment = max(0.0, float(increment));
        return (
            increment > 0.0
            and epoch >= startEpoch
            and ((epoch - startEpoch) % interval == 0)
        );

    #-----------------------------#
    def updatePsiAdaptiveConstraintWeight_(self, epoch, weightAttribute,
                                           metricValue,
                                           threshold, requirement = 'at_most',
                                           startEpoch = 300,
                                           interval = 50,
                                           increment = 0.5):
        currentWeight = max(
            0.0,
            float(getattr(self, weightAttribute, 0.0))
        );
        if(
            not self.shouldCheckPsiAdaptiveConstraintWeights(
                epoch,
                startEpoch=startEpoch,
                interval=interval,
                increment=increment
            )
        ):
            return False;

        metricValue = float(metricValue);
        threshold = float(threshold);
        requirement = str(requirement).strip().lower();
        if(requirement not in {'at_most', 'at_least'}):
            raise ValueError("requirement must be 'at_most' or 'at_least'.");
        if(not np.isfinite(metricValue) or not np.isfinite(threshold)):
            return False;

        violated = (
            metricValue > threshold
            if(requirement == 'at_most')
            else metricValue < threshold
        );
        if(violated):
            updatedWeight = currentWeight + max(0.0, float(increment));
            setattr(self, weightAttribute, updatedWeight);
            return True;
        return False;

    #-----------------------------#
    def getCurrentPsiBaseSingularityTensors(self, device = None, dtype = None):
        if(getattr(self, 'psiSingularityChargesTorch', None) is None):
            coords = torch.zeros((0,2), device=self.device, dtype=torch.float32);
            charges = torch.zeros((0,), device=self.device, dtype=torch.float32);
        else:
            charges = self.getCurrentPsiBaseSingularityCharges();
            if(getattr(self, 'psiSingularityCoordsParam', None) is None):
                coords = torch.zeros((0,2), device=self.device, dtype=torch.float32);
            else:
                coords = self.psiSingularityCoordsParam;
        weights = self.getCurrentPsiBaseSingularityActivations();

        if(device is not None):
            coords = coords.to(device=device);
            charges = charges.to(device=device);
            weights = weights.to(device=device);
        if(dtype is not None):
            coords = coords.to(dtype=dtype);
            charges = charges.to(dtype=dtype);
            weights = weights.to(dtype=dtype);
        return coords, charges, weights;

    #-----------------------------#
    def getCurrentPsiSingularityTensors(self, device = None, dtype = None):
        coords, charges, weights = self.getCurrentPsiBaseSingularityTensors(
            device=device, dtype=dtype
        );
        if(coords.shape[0] == 0):
            return coords, charges, weights;

        baseSingularities = list(getattr(self, 'psiBaseSingularities', []));
        hasMirrorList = [
            bool(s.get('has_mirror', False)) for s in baseSingularities
        ];
        if(not any(hasMirrorList)):
            return coords, charges, weights;

        mirrorMask = torch.tensor(
            hasMirrorList,
            device=coords.device,
            dtype=torch.bool
        );
        axisInfo = getattr(self, 'psiMirrorAxisInfo', None);
        if(axisInfo is None):
            return coords, charges, weights;

        mirrorCoords = coords[mirrorMask,:].clone();
        if(axisInfo['kind'] == 'vertical'):
            mirrorCoords[:,0] = 2.0*float(axisInfo['coord']) - mirrorCoords[:,0];
        else:
            mirrorCoords[:,1] = 2.0*float(axisInfo['coord']) - mirrorCoords[:,1];
        if(
            hasattr(self, 'psiSingularityGlobalLowerBoundTorch')
            and hasattr(self, 'psiSingularityGlobalUpperBoundTorch')
        ):
            lower = self.psiSingularityGlobalLowerBoundTorch.to(
                device=mirrorCoords.device, dtype=mirrorCoords.dtype
            ).view(1,2);
            upper = self.psiSingularityGlobalUpperBoundTorch.to(
                device=mirrorCoords.device, dtype=mirrorCoords.dtype
            ).view(1,2);
            mirrorCoords = torch.max(torch.min(mirrorCoords, upper), lower);
        mirrorCharges = -charges[mirrorMask];
        mirrorWeights = weights[mirrorMask];
        coordsExpanded = [];
        chargesExpanded = [];
        weightsExpanded = [];
        mirrorCursor = 0;
        for idx, hasMirror in enumerate(hasMirrorList):
            coordsExpanded.append(coords[idx:idx+1,:]);
            chargesExpanded.append(charges[idx:idx+1]);
            weightsExpanded.append(weights[idx:idx+1]);
            if(hasMirror):
                coordsExpanded.append(mirrorCoords[mirrorCursor:mirrorCursor+1,:]);
                chargesExpanded.append(mirrorCharges[mirrorCursor:mirrorCursor+1]);
                weightsExpanded.append(mirrorWeights[mirrorCursor:mirrorCursor+1]);
                mirrorCursor += 1;
        coords = torch.cat(coordsExpanded, dim=0);
        charges = torch.cat(chargesExpanded, dim=0);
        weights = torch.cat(weightsExpanded, dim=0);
        return coords, charges, weights;

    #-----------------------------#
    def getCurrentPsiSingularities(self):
        coords, charges, _weights = self.getCurrentPsiBaseSingularityTensors(
            device=self.device, dtype=torch.float32
        );
        coordsNP = coords.detach().cpu().numpy();
        chargesNP = charges.detach().cpu().numpy();
        singularities = [];
        axisInfo = getattr(self, 'psiMirrorAxisInfo', None);
        baseSingularities = list(getattr(self, 'psiBaseSingularities', []));
        for idx in range(coordsNP.shape[0]):
            meta = baseSingularities[idx] if idx < len(baseSingularities) else {};
            pairId = int(meta.get('pair_id', idx));
            qk = float(chargesNP[idx]);
            effectiveQ = qk;
            chargeThreshold = (
                float(getattr(self, 'psiSingularityChargeThreshold', 0.0))
                if bool(getattr(self, 'psiOptimizeSingularityCharges', False))
                else 1.0e-8
            );
            active = bool(abs(qk) > chargeThreshold);
            baseEntry = {
                'x': float(coordsNP[idx,0]),
                'y': float(coordsNP[idx,1]),
                'q': qk,
                'effective_q': effectiveQ,
                'active': active,
                'pair_id': pairId,
                'mirror_role': meta.get('mirror_role', 'single'),
                'is_mirror': False,
                'has_mirror': bool(meta.get('has_mirror', False)),
                'source': meta.get('source', 'manual')
            };
            singularities.append(baseEntry);
            if(bool(meta.get('has_mirror', False)) and (axisInfo is not None)):
                mirrorEntry = dict(baseEntry);
                if(axisInfo['kind'] == 'vertical'):
                    mirrorEntry['x'] = 2.0*float(axisInfo['coord']) - baseEntry['x'];
                else:
                    mirrorEntry['y'] = 2.0*float(axisInfo['coord']) - baseEntry['y'];
                if(
                    hasattr(self, 'psiSingularityGlobalLowerBoundTorch')
                    and hasattr(self, 'psiSingularityGlobalUpperBoundTorch')
                ):
                    lower = self.psiSingularityGlobalLowerBoundTorch.detach().cpu().numpy();
                    upper = self.psiSingularityGlobalUpperBoundTorch.detach().cpu().numpy();
                    mirrorEntry['x'] = float(np.clip(mirrorEntry['x'], lower[0], upper[0]));
                    mirrorEntry['y'] = float(np.clip(mirrorEntry['y'], lower[1], upper[1]));
                mirrorEntry['q'] = -baseEntry['q'];
                mirrorEntry['effective_q'] = -baseEntry['effective_q'];
                mirrorEntry['mirror_role'] = 'mirror';
                mirrorEntry['is_mirror'] = True;
                mirrorEntry['mirror_of'] = pairId;
                mirrorEntry['has_mirror'] = False;
                singularities.append(mirrorEntry);
        return singularities;

    #-----------------------------#
    def buildPsiSingularityExclusionMask(self, points):
        if(torch.is_tensor(points)):
            device = points.device;
            dtype = points.dtype;
        else:
            device = self.device;
            dtype = torch.float32;

        materialPointMask = self.buildMaterialPointMask(
            points,
            excludeDensityVoids=bool(getattr(self, 'psiExcludeDensityVoids', False)),
            densityThreshold=float(getattr(self, 'psiDensityVoidThreshold', 0.3))
        );
        if(not torch.is_tensor(materialPointMask)):
            materialPointMask = torch.tensor(
                materialPointMask, device=device, dtype=torch.bool
            );
        return materialPointMask;

    #-----------------------------#
    def getPsiTrainingNodeIndices(self, nodeXY):
        if(bool(getattr(self, 'psiExcludeDensityVoids', False))):
            validMask = self.buildDensityMaterialPointMask(
                nodeXY,
                densityThreshold=float(getattr(self, 'psiDensityVoidThreshold', 0.3))
            );
        else:
            validMask = torch.ones(
                (nodeXY.reshape(-1, 2).shape[0],), device=nodeXY.device, dtype=torch.bool
            );
        validIdx = torch.nonzero(validMask, as_tuple=False).view(-1);
        self.psiTrainingNodeMask = validMask;
        self.psiTrainingEligibleNodeCount = int(validIdx.shape[0]);
        self.psiTrainingExcludedNodeCount = int(validMask.shape[0] - validIdx.shape[0]);
        self.psiTrainingDensityVoidNodeCount = self.psiTrainingExcludedNodeCount;
        return validIdx;

    #-----------------------------#
    def computePsiRawSingularityTerm(self, x, coords, charges):
        if(coords.shape[0] == 0):
            return torch.zeros((x.shape[0],), device=x.device, dtype=x.dtype);

        term = torch.zeros((x.shape[0],), device=x.device, dtype=x.dtype);
        coreRadius = max(
            0.0,
            float(getattr(self, 'psiSingularityAtan2CoreRadius', 0.0) or 0.0)
        );
        coreRadiusSq = coreRadius*coreRadius;
        for idx in range(coords.shape[0]):
            effectiveCharge = charges[idx];
            dx = x[:,0] - coords[idx,0];
            dy = x[:,1] - coords[idx,1];
            if(coreRadius > 0.0):
                # Exact atan2 value; regularized sensitivities with r_c (Appendix B, Eq. B.17).
                angle = regularized_atan2(
                    dy,
                    dx,
                    epsilon=coreRadiusSq
                );
            else:
                angle = torch.atan2(dy, dx);
            term = term + (effectiveCharge/(2.0*np.pi))*angle;
        return term;

    #-----------------------------#
    def computePsiSingularityTerm(self, x):
        coords, charges, _weights = self.getCurrentPsiSingularityTensors(
            device=x.device, dtype=x.dtype
        );
        return self.computePsiRawSingularityTerm(x, coords, charges);

    #-----------------------------#
    def computePsiBackgroundTerm(self, psiInput):
        return self.psiNet(psiInput);

    #-----------------------------#
    def computePsiSmoothValue(self, x, enforceSymmetry = False):
        psiInput = self.preparePsiInput(x, enforceSymmetry);
        psiValue = self.computePsiBackgroundTerm(psiInput);
        baseSource = psiInput if(enforceSymmetry) else x;
        if(bool(getattr(self, 'psiUseLinearBaseField', False))):
            axis = str(getattr(self, 'psiLinearBaseAxis', 'y')).lower();
            scale = float(getattr(self, 'psiLinearBaseScale', 1.0));
            if(axis == 'x'):
                psiValue = psiValue + scale*baseSource[:,0];
            else:
                psiValue = psiValue + scale*baseSource[:,1];
        phaseOffset = getattr(self, 'psiPhaseOffset', 0.0);
        if(phaseOffset is not None):
            phaseOffset = float(phaseOffset);
            if(phaseOffset != 0.0):
                psiValue = psiValue + phaseOffset;
        return psiValue;

    #-----------------------------#
    def computePsiValue(self, x, enforceSymmetry = False,
                        includeSingularityTerm = True):
        psiValue = self.computePsiSmoothValue(
            x,
            enforceSymmetry=enforceSymmetry
        );
        if(bool(includeSingularityTerm)):
            psiValue = psiValue + self.computePsiSingularityTerm(x);
        return psiValue;

    #-----------------------------#
    def initializePsiAnisotropicComplianceObjective(self, psiSettings, densityField = None):
        useComplianceObjective = bool(
            psiSettings.get('useAnisotropicCompliance', True)
        );
        self.psiSingularityFailureLossWeight = max(
            0.0,
            float(
                psiSettings.get(
                    'singularityFailureLossWeight',
                    psiSettings.get(
                        'singularityGammaLossWeight',
                        psiSettings.get('singularityFailureIndexLossWeight', 0.0)
                    )
                )
            )
        );
        self.psiShowFailureIndexInStiffness = bool(
            psiSettings.get('showFailureIndexInStiffness', False)
        );
        self.psiUseSingularityFailureEvaluation = bool(
            self.psiSingularityFailureLossWeight > 0.0
            or self.psiShowFailureIndexInStiffness
        );
        self.psiUseAnisotropicStructuralObjective = useComplianceObjective;
        self.psiUseAnisotropicCompliance = bool(self.psiUseAnisotropicStructuralObjective);
        defaultObjectiveWeight = psiSettings.get(
            'complianceLossWeight',
            psiSettings.get(
                'anisotropicComplianceLossWeight',
                psiSettings.get('objectiveLossWeight', 1.0)
            )
        );
        self.psiComplianceLossWeight = max(
            0.0,
            float(defaultObjectiveWeight)
        );
        if((not self.psiUseAnisotropicStructuralObjective) or self.psiComplianceLossWeight <= 0.0):
            self.psiUseAnisotropicCompliance = False;
            self.psiUseAnisotropicStructuralObjective = False;
            self.psiComplianceLossWeight = 0.0;
            self.psiAnisotropicFE = None;
            return;

        materialDefaults = get_material_settings();
        defaultMaterial = materialDefaults['anisotropicMaterial'];
        material = dict(psiSettings.get('anisotropicMaterial', defaultMaterial));
        for key, value in defaultMaterial.items():
            material.setdefault(key, value);
        self.psiComplianceMaterial = material;
        self.psiSingularityElementRadius = max(
            1.0e-12,
            float(
                psiSettings.get(
                    'singularityElementRadius',
                    min(float(self.FE.elemSize[0]), float(self.FE.elemSize[1]))
                )
            )
        );
        self.psiSingularityElementKernelPower = max(
            1.0e-12,
            float(psiSettings.get('singularityElementKernelPower', 2.0))
        );
        self.psiSingularityIndicatorSensitivityClip = max(
            0.0,
            float(psiSettings.get('singularityIndicatorSensitivityClip', 0.0))
        );
        isotropicMaterial = psiSettings.get('isotropicMaterial', {});
        self.psiSingularityElementEr = float(
            isotropicMaterial.get('E', materialDefaults['isotropicMaterial']['E'])
        );
        self.psiSingularityElementNu = float(
            isotropicMaterial.get('nu', materialDefaults['isotropicMaterial']['nu'])
        );
        singularityMaterial = {
            'E': self.psiSingularityElementEr,
            'nu': self.psiSingularityElementNu
        };
        self.psiAnisotropicFE = AnisotropicFE(
            self.FE,
            material,
            singularity_material=singularityMaterial
        );
        self.psiSingularityElementIndicator = np.zeros((self.FE.numElems,), dtype=float);
        self.psiSingularityElementCount = 0;

        self.psiComplianceDensityMode = 'provided';
        if(densityField is None):
            densityField = getattr(self, 'density', None);
        if(densityField is None):
            densityField = np.ones((self.FE.numElems,), dtype=float);
        densityField = np.asarray(densityField, dtype=float).reshape(-1);
        if(densityField.size != self.FE.numElems):
            raise ValueError('anisotropic compliance density size mismatch with FE.numElems.');
        self.psiComplianceDensityField = self.clipDensityField(densityField);
        self.psiCompliancePenal = float(
            psiSettings.get(
                'anisotropicPenal',
                psiSettings.get('compliancePenal', getattr(self.FE, 'penal', 1.0))
            )
        );
        self.psiComplianceDensityFloor = float(
            psiSettings.get(
                'anisotropicDensityFloor',
                psiSettings.get('densityFloor', materialDefaults['densityFloor'])
            )
        );
        reference = psiSettings.get('complianceReference', None);
        self.psiComplianceReference = None if(reference is None) else max(
            abs(float(reference)),
            1.0e-12
        );
        defaultResinStrengths = materialDefaults['resinStrengths'];
        self.psiResinStrengths = dict(
            psiSettings.get(
                'resinStrengths',
                psiSettings.get('resinStrengthMaterial', defaultResinStrengths)
            )
        );
        for key, value in defaultResinStrengths.items():
            self.psiResinStrengths.setdefault(key, value);
        self.psiSingularityFailureLossWeight = max(
            0.0,
            float(getattr(self, 'psiSingularityFailureLossWeight', 0.0))
        );
        self.psiSingularityFailureLimit = float(
            psiSettings.get(
                'singularityFailureLimit',
                psiSettings.get('singularityGammaLimit', 1.0)
            )
        );
        self.psiSingularityFailureCheckLimit = float(
            psiSettings.get(
                'singularityFailureCheckLimit',
                self.psiSingularityFailureLimit
            )
        );
        self.psiSingularityFailureNeighborhoodThreshold = max(
            0.0,
            float(psiSettings.get('singularityFailureNeighborhoodThreshold', 0.01))
        );
        self.psiSingularityFailureDensityThreshold = max(
            0.0,
            float(
                psiSettings.get(
                    'singularityFailureDensityThreshold',
                    psiSettings.get('singularityDensityVoidThreshold', 0.1)
                )
            )
        );
        self.psiSingularityFailureSoftmaxTau = max(
            1.0e-12,
            float(
                psiSettings.get(
                    'singularityFailureSoftmaxTau',
                    psiSettings.get('singularityGammaSoftmaxTau', 0.05)
                )
            )
        );
        self.psiSingularityFailureSensitivityClip = max(
            0.0,
            float(psiSettings.get('singularityFailureSensitivityClip', 0.0))
        );
        self.psiComplianceValue = None;
        self.psiInitialCompliance = None;
        self.psiFinalCompliance = None;
        self.psiComplianceGradientNorm = None;
        self.psiComplianceTheta = None;
        self.psiStrengthValue = None;
        self.psiStrengthMaxFailureIndex = None;
        self.psiStrengthFailureIndex = None;
        self.psiStrengthResinFailureIndex = None;
        self.psiStrengthLocalStress = None;
        self.psiStrengthGradientNorm = None;
        self.psiStrengthMaxFailureElement = -1;
        self.psiStrengthMaxFailureIsSingularity = np.nan;
        self.psiStrengthMaxFailureSingularityIndicator = np.nan;
        self.psiSingularityFailureLossValue = 0.0;
        self.psiSingularityFailureMax = 0.0;
        self.psiSingularityFailureLocalIndex = None;
        self.psiResinFailureElementMask = np.zeros(
            (self.FE.numElems,),
            dtype=bool
        );
        self.psiSingularityFailureMask = np.zeros(
            (0, self.FE.numElems),
            dtype=bool
        );
        self.psiSingularityFailureSelectedCount = np.zeros((0,), dtype=int);
        self.psiSingularityFailureGradientNorm = 0.0;
        self.psiSingularityFailureLossTorch = None;
        singularityText = (
            ", singularity_cells=isotropic_resin "
            f"(Er={self.psiSingularityElementEr:.3g}, "
            f"nu={self.psiSingularityElementNu:.3g}, "
            "Ie=gaussian, "
            f"r={self.psiSingularityElementRadius:.3g}, "
            f"p={self.psiSingularityElementKernelPower:.3g})"
        );
        objectiveText = "anisotropic compliance objective";
        strengthText = '';
        if(self.hasActivePsiSingularityFailureEvaluation()):
            strengthText = (
                ", criterion=local resin von Mises"
                f", resin Siso={self.psiResinStrengths.get('Siso', 48.0):.3g}"
                ", stress_eval=center"
                f", rho_mat={self.psiSingularityFailureDensityThreshold:.3g}"
                f", I_loc={self.psiSingularityFailureNeighborhoodThreshold:.3g}"
                f", tau_gamma={self.psiSingularityFailureSoftmaxTau:.3g}"
                f", gamma_limit={self.psiSingularityFailureLimit:.3g}"
                f", lambda_sing_gamma={self.psiSingularityFailureLossWeight:.3e}"
            );
        print(
            f"Psi {objectiveText} is on; "
            f"weight={self.psiComplianceLossWeight:.3e}, "
            f"material Ex={material['Ex']:.3g}, Ey={material['Ey']:.3g}, "
            f"Gxy={material['Gxy']:.3g}, nuxy={material['nuxy']:.3g}, "
            f"nuyx={material['nuyx']:.3g}, "
            f"density_mode={self.psiComplianceDensityMode}"
            f"{singularityText}"
            f"{strengthText}."
        );
    def hasPsiSingularityElementMaterial(self):
        return (
            bool(getattr(self, 'psiUseAnisotropicCompliance', False))
            and (getattr(self, 'psiAnisotropicFE', None) is not None)
            and getattr(self.psiAnisotropicFE, 'DSingularity', None) is not None
        );

    #-----------------------------#
    def getPsiSingularityElementWeightValues(self, weights, charges = None):
        values = torch.ones_like(weights);

        if(charges is not None):
            charges = charges.to(device=values.device, dtype=values.dtype);
            values = torch.abs(charges);
            # I_e is a phase interpolation indicator and must stay in [0, 1].
            values = torch.clamp(values, 0.0, 1.0);
        return values;

    #-----------------------------#
    def computePsiIndividualSingularityIndicatorsAtPointsTorch(
            self, points, coords = None):
        points = torch.as_tensor(points);
        points = points.reshape((-1, points.shape[-1]));
        if(coords is None):
            coords, _charges, _weights = self.getCurrentPsiSingularityTensors(
                device=points.device,
                dtype=points.dtype
            );
        else:
            coords = torch.as_tensor(
                coords,
                device=points.device,
                dtype=points.dtype
            ).reshape((-1, points.shape[-1]));
        if(coords.shape[0] == 0):
            return torch.zeros(
                (points.shape[0], 0),
                device=points.device,
                dtype=points.dtype
            );

        radius = max(
            float(getattr(self, 'psiSingularityElementRadius', 1.0)),
            1.0e-12
        );
        kernelPower = max(
            float(getattr(self, 'psiSingularityElementKernelPower', 2.0)),
            1.0e-12
        );
        diff = points[:,None,:] - coords[None,:,:];
        distSq = torch.sum(diff*diff, dim=2);
        normalizedDistSq = torch.clamp(distSq/(radius*radius), min=0.0);
        return torch.exp(
            -0.5*torch.pow(normalizedDistSq, 0.5*kernelPower)
        );

    #-----------------------------#
    def computePsiSingularityElementIndicatorTorch(self, device = None, dtype = None,
                                                   fe = None):
        if(device is None):
            device = self.device;
        if(dtype is None):
            dtype = torch.float32;
        if(fe is None):
            fe = self.FE;

        zeros = torch.zeros((int(fe.numElems),), device=device, dtype=dtype);
        if(not self.hasPsiSingularityElementMaterial()):
            return zeros;
        coords, charges, weights = self.getCurrentPsiSingularityTensors(
            device=device,
            dtype=dtype
        );
        if(coords.shape[0] == 0):
            return zeros;

        elemXY = torch.tensor(
            np.asarray(fe.elemCenters, dtype=float),
            device=device,
            dtype=dtype
        );
        kernel = self.computePsiIndividualSingularityIndicatorsAtPointsTorch(
            elemXY,
            coords=coords
        );
        values = self.getPsiSingularityElementWeightValues(
            weights,
            charges=charges
        ).view(1, -1);
        contribution = torch.clamp(values*kernel, 0.0, 1.0);

        indicator = 1.0 - torch.prod(1.0 - contribution, dim=1);
        return torch.clamp(indicator, 0.0, 1.0);
    #-----------------------------#
    def computePsiIndividualSingularityIndicatorsTorch(self, device = None,
                                                        dtype = None,
                                                        fe = None):
        if(device is None):
            device = self.device;
        if(dtype is None):
            dtype = torch.float32;
        if(fe is None):
            fe = self.FE;
        if(not self.hasPsiSingularityElementMaterial()):
            return torch.zeros((0, fe.numElems), device=device, dtype=dtype);

        coords, _charges, _weights = self.getCurrentPsiSingularityTensors(
            device=device,
            dtype=dtype
        );
        if(coords.shape[0] == 0):
            return torch.zeros((0, fe.numElems), device=device, dtype=dtype);

        elemXY = torch.tensor(
            np.asarray(fe.elemCenters, dtype=float),
            device=device,
            dtype=dtype
        );
        return self.computePsiIndividualSingularityIndicatorsAtPointsTorch(
            elemXY,
            coords=coords
        ).transpose(0, 1);

    #-----------------------------#
    def computePsiSingularityFailureMaskTorch(self, densityTensor, fe = None):
        if(fe is None):
            fe = self.FE;
        if(densityTensor is None):
            return torch.zeros(
                (0, fe.numElems),
                device=self.device,
                dtype=torch.bool
            );
        densityTensor = densityTensor.reshape(-1);
        if(densityTensor.numel() != int(fe.numElems)):
            raise ValueError(
                'Density size must match fe.numElems.'
            );

        individualIndicator = self.computePsiIndividualSingularityIndicatorsTorch(
            device=densityTensor.device,
            dtype=densityTensor.dtype,
            fe=fe
        );
        neighborhoodThreshold = float(
            getattr(self, 'psiSingularityFailureNeighborhoodThreshold', 0.01)
        );
        densityThreshold = float(
            getattr(self, 'psiSingularityFailureDensityThreshold', 0.1)
        );
        neighborhoodMask = individualIndicator > neighborhoodThreshold;
        materialMask = densityTensor > densityThreshold;
        failureMask = neighborhoodMask & materialMask.view(1, -1);

        if(fe is self.FE):
            self.psiResinFailureElementMask = (
                materialMask.detach().cpu().numpy().astype(bool)
            );
            self.psiSingularityFailureMask = (
                failureMask.detach().cpu().numpy().astype(bool)
            );
            self.psiSingularityFailureSelectedCount = np.count_nonzero(
                self.psiSingularityFailureMask,
                axis=1
            ).astype(int);
        return failureMask;

    #-----------------------------#
    def computePsiSingularityFailureChargeWeightsTorch(self, device = None,
                                                       dtype = None):
        if(device is None):
            device = self.device;
        if(dtype is None):
            dtype = torch.float32;
        if(not self.hasPsiSingularityElementMaterial()):
            return torch.zeros((0,), device=device, dtype=dtype);
        coords, charges, _weights = self.getCurrentPsiSingularityTensors(
            device=device,
            dtype=dtype
        );
        if(coords.shape[0] == 0):
            return torch.zeros((0,), device=device, dtype=dtype);
        return torch.abs(charges);

    #-----------------------------#
    def buildPsiSingularityElementIndicator(self):
        if(not self.hasPsiSingularityElementMaterial()):
            return np.zeros((self.FE.numElems,), dtype=float);
        indicator = self.computePsiSingularityElementIndicatorTorch(
            device=self.device,
            dtype=torch.float32
        );
        return indicator.detach().cpu().numpy().reshape(-1);

    #-----------------------------#
    def updatePsiAnisotropicSingularityIndicator(self, report = False):
        if(not self.hasPsiSingularityElementMaterial()):
            self.psiSingularityElementIndicator = None;
            self.psiSingularityElementCount = 0;
            return None;
        indicator = self.buildPsiSingularityElementIndicator();
        self.psiSingularityElementIndicator = indicator;
        self.psiSingularityElementCount = int(np.count_nonzero(indicator > 1.0e-6));
        if(bool(report)):
            maxIndicator = 0.0 if(indicator.size == 0) else float(np.max(indicator));
            print(
                "Psi singularity material indicator: "
                f"I_e>1e-6 on {self.psiSingularityElementCount}/{self.FE.numElems} "
                f"elements, max I_e={maxIndicator:.3f}; "
                "these cells are blended toward isotropic resin-like stiffness."
            );
        return indicator;

    #-----------------------------#
    def computePsiElementFiberAngles(self, elementXY, enforceSymmetry = False,
                                     eps = 1.0e-8, createGraph = True,
                                     includeSingularityTerm = True):
        xElem = elementXY.clone().detach().requires_grad_(True);
        psiElem = self.computePsiValue(
            xElem,
            enforceSymmetry=bool(enforceSymmetry),
            includeSingularityTerm=includeSingularityTerm
        );
        gradPsi = grad(
            psiElem.sum(),
            xElem,
            create_graph=bool(createGraph),
            retain_graph=bool(createGraph)
        )[0];
        psiX = gradPsi[:,0];
        psiY = gradPsi[:,1];
        gradNormSq = psiX*psiX + psiY*psiY;
        # Tian et al.: tangent t=[dpsi/dy, -dpsi/dx], so theta=atan2(t_y,t_x).
        theta = regularized_atan2(-psiX, psiY, epsilon=eps);
        lowGradientMask = gradNormSq < float(eps);
        baseAxis = str(getattr(self, 'psiLinearBaseAxis', 'y')).strip().lower();
        baseTheta = -0.5*np.pi if(baseAxis == 'x') else 0.0;
        theta = torch.where(
            lowGradientMask,
            torch.full_like(theta, float(baseTheta)),
            theta
        );
        if(not bool(createGraph)):
            self.psiLowGradientFallbackCount = int(
                torch.count_nonzero(lowGradientMask).detach().cpu().item()
            );
        gradNorm = torch.sqrt(gradNormSq + float(eps));
        return theta, gradNorm;

    #-----------------------------#
    def computePsiElementIsoCurvature(self, elementXY, enforceSymmetry = False,
                                      eps = 1.0e-8):
        """Evaluate iso-contour curvature of the smooth background field."""
        xElem = elementXY.clone().detach().requires_grad_(True);
        psiElem = self.computePsiSmoothValue(
            xElem,
            enforceSymmetry=bool(enforceSymmetry)
        );
        gradPsi = grad(
            psiElem.sum(),
            xElem,
            create_graph=True,
            retain_graph=True
        )[0];
        psiX = gradPsi[:,0];
        psiY = gradPsi[:,1];
        gradPsiX = grad(
            psiX.sum(),
            xElem,
            create_graph=True,
            retain_graph=True
        )[0];
        gradPsiY = grad(
            psiY.sum(),
            xElem,
            create_graph=True,
            retain_graph=True
        )[0];
        psiXX = gradPsiX[:,0];
        psiXY = 0.5*(gradPsiX[:,1] + gradPsiY[:,0]);
        psiYY = gradPsiY[:,1];
        gradNormSq = psiX*psiX + psiY*psiY;
        numerator = (
            psiXX*psiY*psiY
            - 2.0*psiX*psiY*psiXY
            + psiYY*psiX*psiX
        );
        denominator = torch.pow(gradNormSq + float(eps), 1.5);
        curvature = numerator/denominator;
        gradNorm = torch.sqrt(gradNormSq + float(eps));
        return curvature, gradNorm;

    #-----------------------------#
    def psiAnisotropicComplianceLoss(self, theta,
                                     densityTensor = None, eps = 1.0e-8):
        if(
            (not bool(getattr(self, 'psiUseAnisotropicCompliance', False)))
            or (getattr(self, 'psiAnisotropicFE', None) is None)
        ):
            zero = torch.zeros((), device=theta.device, dtype=theta.dtype);
            return zero, 0.0, 0.0;

        thetaNP = theta.detach().cpu().numpy().reshape(-1);
        indicatorTorch = None;
        singularityIndicator = None;
        if(self.hasPsiSingularityElementMaterial()):
            indicatorTorch = self.computePsiSingularityElementIndicatorTorch(
                device=theta.device,
                dtype=theta.dtype
            );
            singularityIndicator = indicatorTorch.detach().cpu().numpy().reshape(-1);
            self.psiSingularityElementIndicator = singularityIndicator.copy();
            self.psiSingularityElementCount = int(np.count_nonzero(singularityIndicator > 1.0e-6));
        densityField = self.psiComplianceDensityField;
        if(densityTensor is not None):
            densityField = densityTensor.detach().cpu().numpy().reshape(-1);
        result = self.psiAnisotropicFE.solve(
            densityField,
            thetaNP,
            penal=self.psiCompliancePenal,
            density_floor=self.psiComplianceDensityFloor,
            singularity_indicator=singularityIndicator,
        );
        compliance = float(result['compliance']);
        dComplianceDTheta = np.asarray(result['dcompliance_dtheta'], dtype=float).reshape(-1);
        dComplianceDDensity = result.get('dcompliance_ddensity', None);
        dComplianceDIndicator = result.get('dcompliance_dindicator', None);
        if(self.psiComplianceReference is None):
            self.psiComplianceReference = max(abs(compliance), float(eps));
        reference = max(float(self.psiComplianceReference), float(eps));
        gradNP = dComplianceDTheta/reference;

        gradClip = float(getattr(self, 'psiComplianceSensitivityClip', 0.0) or 0.0);
        if(gradClip > 0.0):
            gradNP = np.clip(gradNP, -gradClip, gradClip);

        gradTheta = torch.tensor(gradNP, device=theta.device, dtype=theta.dtype);
        value = torch.tensor(compliance/reference, device=theta.device, dtype=theta.dtype);
        loss = value + torch.sum((theta - theta.detach())*gradTheta);
        gradDensityNorm = 0.0;
        if((densityTensor is not None) and (dComplianceDDensity is not None)):
            gradDensityNP = (
                np.asarray(dComplianceDDensity, dtype=float).reshape(-1)
                / reference
            );
            if(gradClip > 0.0):
                gradDensityNP = np.clip(gradDensityNP, -gradClip, gradClip);
            gradDensity = torch.tensor(
                gradDensityNP,
                device=densityTensor.device,
                dtype=densityTensor.dtype
            );
            loss = loss + torch.sum(
                (densityTensor - densityTensor.detach())*gradDensity
            );
            gradDensityNorm = float(np.linalg.norm(gradDensityNP));
        gradIndicatorNorm = 0.0;
        if((indicatorTorch is not None) and (dComplianceDIndicator is not None)):
            gradIndicatorNP = np.asarray(dComplianceDIndicator, dtype=float).reshape(-1)/reference;
            indicatorGradClip = float(
                getattr(self, 'psiSingularityIndicatorSensitivityClip', 0.0) or 0.0
            );
            if(indicatorGradClip > 0.0):
                gradIndicatorNP = np.clip(gradIndicatorNP, -indicatorGradClip, indicatorGradClip);
            gradIndicator = torch.tensor(
                gradIndicatorNP,
                device=theta.device,
                dtype=theta.dtype
            );
            loss = loss + torch.sum(
                (indicatorTorch - indicatorTorch.detach())*gradIndicator
            );
            gradIndicatorNorm = float(np.linalg.norm(gradIndicatorNP));

        self.psiComplianceValue = compliance;
        self.psiComplianceDensityGradientNorm = float(gradDensityNorm);
        self.psiComplianceGradientNorm = float(
            np.sqrt(
                float(np.linalg.norm(gradNP))**2
                + gradDensityNorm**2
                + gradIndicatorNorm**2
            )
        );
        self.psiComplianceTheta = thetaNP.copy();
        return loss, compliance, self.psiComplianceGradientNorm;

    #-----------------------------#
    def psiComplianceWithSingularityFailureLoss(self, theta,
                                                densityTensor = None,
                                                eps = 1.0e-8):
        if(
            (not bool(getattr(self, 'psiUseAnisotropicCompliance', False)))
            or (getattr(self, 'psiAnisotropicFE', None) is None)
        ):
            zero = torch.zeros((), device=theta.device, dtype=theta.dtype);
            self.psiSingularityFailureLossTorch = zero;
            return zero, 0.0, 0.0, zero;

        thetaNP = theta.detach().cpu().numpy().reshape(-1);
        densityField = self.psiComplianceDensityField;
        if(densityTensor is not None):
            densityField = densityTensor.detach().cpu().numpy().reshape(-1);

        indicatorTorch = None;
        singularityIndicator = None;
        if(self.hasPsiSingularityElementMaterial()):
            indicatorTorch = self.computePsiSingularityElementIndicatorTorch(
                device=theta.device,
                dtype=theta.dtype
            );
            singularityIndicator = indicatorTorch.detach().cpu().numpy().reshape(-1);
            self.psiSingularityElementIndicator = singularityIndicator.copy();
            self.psiSingularityElementCount = int(np.count_nonzero(singularityIndicator > 1.0e-6));

        densityForFailureMaskTorch = (
            densityTensor
            if densityTensor is not None
            else torch.tensor(
                np.asarray(densityField, dtype=float),
                device=theta.device,
                dtype=theta.dtype
            )
        );
        singularityFailureMaskTorch = None;
        singularityFailureMask = None;
        singularityFailureChargeWeightsTorch = None;
        singularityFailureChargeWeights = None;
        if(self.hasActivePsiSingularityFailureEvaluation()):
            singularityFailureMaskTorch = self.computePsiSingularityFailureMaskTorch(
                densityForFailureMaskTorch
            );
            singularityFailureMask = (
                singularityFailureMaskTorch.detach().cpu().numpy().astype(bool)
            );
            singularityFailureChargeWeightsTorch = (
                self.computePsiSingularityFailureChargeWeightsTorch(
                    device=theta.device,
                    dtype=theta.dtype
                )
            );
            singularityFailureChargeWeights = (
                singularityFailureChargeWeightsTorch.detach().cpu().numpy()
            );

        result = self.psiAnisotropicFE.solve_compliance_with_resin_failure(
            densityField,
            thetaNP,
            resin_strength_property=getattr(self, 'psiResinStrengths', {}),
            penal=self.psiCompliancePenal,
            density_floor=self.psiComplianceDensityFloor,
            singularity_indicator=singularityIndicator,
            singularity_failure_mask=singularityFailureMask,
            singularity_failure_charge_weights=singularityFailureChargeWeights,
            singularity_failure_limit=getattr(
                self,
                'psiSingularityFailureLimit',
                1.0
            ),
            singularity_failure_softmax_tau=getattr(
                self,
                'psiSingularityFailureSoftmaxTau',
                0.05
            ),
        );

        compliance = float(result['compliance']);
        dComplianceDTheta = np.asarray(
            result['dcompliance_dtheta'],
            dtype=float
        ).reshape(-1);
        dComplianceDDensity = result.get('dcompliance_ddensity', None);
        dComplianceDIndicator = result.get('dcompliance_dindicator', None);
        if(self.psiComplianceReference is None):
            self.psiComplianceReference = max(abs(compliance), float(eps));
        complianceReference = max(float(self.psiComplianceReference), float(eps));
        complianceGradNP = dComplianceDTheta/complianceReference;

        complianceGradClip = float(
            getattr(self, 'psiComplianceSensitivityClip', 0.0) or 0.0
        );
        if(complianceGradClip > 0.0):
            complianceGradNP = np.clip(
                complianceGradNP,
                -complianceGradClip,
                complianceGradClip
            );

        complianceGradTheta = torch.tensor(
            complianceGradNP,
            device=theta.device,
            dtype=theta.dtype
        );
        complianceLoss = torch.tensor(
            compliance/complianceReference,
            device=theta.device,
            dtype=theta.dtype
        ) + torch.sum((theta - theta.detach())*complianceGradTheta);

        complianceGradDensityNorm = 0.0;
        if((densityTensor is not None) and (dComplianceDDensity is not None)):
            complianceGradDensityNP = (
                np.asarray(dComplianceDDensity, dtype=float).reshape(-1)
                / complianceReference
            );
            if(complianceGradClip > 0.0):
                complianceGradDensityNP = np.clip(
                    complianceGradDensityNP,
                    -complianceGradClip,
                    complianceGradClip
                );
            complianceGradDensity = torch.tensor(
                complianceGradDensityNP,
                device=densityTensor.device,
                dtype=densityTensor.dtype
            );
            complianceLoss = complianceLoss + torch.sum(
                (densityTensor - densityTensor.detach())*complianceGradDensity
            );
            complianceGradDensityNorm = float(np.linalg.norm(complianceGradDensityNP));


        complianceGradIndicatorNorm = 0.0;
        if((indicatorTorch is not None) and (dComplianceDIndicator is not None)):
            complianceGradIndicatorNP = (
                np.asarray(dComplianceDIndicator, dtype=float).reshape(-1)
                / complianceReference
            );
            indicatorGradClip = float(
                getattr(self, 'psiSingularityIndicatorSensitivityClip', 0.0) or 0.0
            );
            if(indicatorGradClip > 0.0):
                complianceGradIndicatorNP = np.clip(
                    complianceGradIndicatorNP,
                    -indicatorGradClip,
                    indicatorGradClip
                );
            complianceGradIndicator = torch.tensor(
                complianceGradIndicatorNP,
                device=theta.device,
                dtype=theta.dtype
            );
            complianceLoss = complianceLoss + torch.sum(
                (indicatorTorch - indicatorTorch.detach())*complianceGradIndicator
            );
            complianceGradIndicatorNorm = float(np.linalg.norm(complianceGradIndicatorNP));

        singularityFailureValue = float(result.get('singularity_failure_loss', 0.0));
        singularityFailureMax = float(result.get('singularity_failure_max', 0.0));
        dSingularityFailureDTheta = np.asarray(
            result.get(
                'dsingularity_failure_dtheta',
                np.zeros_like(dComplianceDTheta)
            ),
            dtype=float
        ).reshape(-1);
        dSingularityFailureDDensity = result.get(
            'dsingularity_failure_ddensity',
            None
        );
        dSingularityFailureDIndicator = result.get(
            'dsingularity_failure_dindicator',
            None
        );
        dSingularityFailureDChargeWeights = result.get(
            'dsingularity_failure_dcharge_weights',
            None
        );

        singGradNP = dSingularityFailureDTheta;
        singGradClip = float(
            getattr(self, 'psiSingularityFailureSensitivityClip', 0.0) or 0.0
        );
        if(singGradClip > 0.0):
            singGradNP = np.clip(singGradNP, -singGradClip, singGradClip);
        singGradTheta = torch.tensor(
            singGradNP,
            device=theta.device,
            dtype=theta.dtype
        );
        singularityFailureLoss = torch.tensor(
            singularityFailureValue,
            device=theta.device,
            dtype=theta.dtype
        ) + torch.sum((theta - theta.detach())*singGradTheta);

        singGradDensityNorm = 0.0;
        if(
            (densityTensor is not None)
            and (dSingularityFailureDDensity is not None)
        ):
            singGradDensityNP = np.asarray(
                dSingularityFailureDDensity,
                dtype=float
            ).reshape(-1);
            if(singGradClip > 0.0):
                singGradDensityNP = np.clip(
                    singGradDensityNP,
                    -singGradClip,
                    singGradClip
                );
            singGradDensity = torch.tensor(
                singGradDensityNP,
                device=densityTensor.device,
                dtype=densityTensor.dtype
            );
            singularityFailureLoss = singularityFailureLoss + torch.sum(
                (densityTensor - densityTensor.detach())*singGradDensity
            );
            singGradDensityNorm = float(np.linalg.norm(singGradDensityNP));


        singGradIndicatorNorm = 0.0;
        singGradChargeNorm = 0.0;
        if(
            (indicatorTorch is not None)
            and (dSingularityFailureDIndicator is not None)
        ):
            singGradIndicatorNP = np.asarray(
                dSingularityFailureDIndicator,
                dtype=float
            ).reshape(-1);
            if(singGradClip > 0.0):
                singGradIndicatorNP = np.clip(
                    singGradIndicatorNP,
                    -singGradClip,
                    singGradClip
                );
            singGradIndicator = torch.tensor(
                singGradIndicatorNP,
                device=theta.device,
                dtype=theta.dtype
            );
            singularityFailureLoss = singularityFailureLoss + torch.sum(
                (indicatorTorch - indicatorTorch.detach())*singGradIndicator
            );
            singGradIndicatorNorm = float(np.linalg.norm(singGradIndicatorNP));

        if(
            (singularityFailureChargeWeightsTorch is not None)
            and (dSingularityFailureDChargeWeights is not None)
        ):
            singGradChargeNP = np.asarray(
                dSingularityFailureDChargeWeights,
                dtype=float
            ).reshape(-1);
            if(singGradClip > 0.0):
                singGradChargeNP = np.clip(
                    singGradChargeNP,
                    -singGradClip,
                    singGradClip
                );
            singGradCharge = torch.tensor(
                singGradChargeNP,
                device=singularityFailureChargeWeightsTorch.device,
                dtype=singularityFailureChargeWeightsTorch.dtype
            );
            singularityFailureLoss = singularityFailureLoss + torch.sum(
                (
                    singularityFailureChargeWeightsTorch
                    - singularityFailureChargeWeightsTorch.detach()
                )
                * singGradCharge
            );
            singGradChargeNorm = float(np.linalg.norm(singGradChargeNP));

        self.psiComplianceValue = compliance;
        self.psiComplianceDensityGradientNorm = float(complianceGradDensityNorm);
        self.psiComplianceGradientNorm = float(
            np.sqrt(
                float(np.linalg.norm(complianceGradNP))**2
                + complianceGradDensityNorm**2
                + complianceGradIndicatorNorm**2
            )
        );
        self.psiComplianceTheta = thetaNP.copy();
        if(densityTensor is not None):
            self.psiComplianceDensityField = self.clipDensityField(
                densityField
            );

        resinFailureIndex = np.asarray(
            result.get(
                'resin_von_mises_failure_index',
                np.full((self.FE.numElems,), np.nan, dtype=float)
            ),
            dtype=float
        ).reshape(-1);
        self.psiStrengthValue = 0.0;
        self.psiStrengthMaxFailureIndex = singularityFailureMax;
        self.psiStrengthFailureIndex = resinFailureIndex.copy();
        self.psiStrengthResinFailureIndex = resinFailureIndex.copy();
        self.psiLastStrengthResult = result;
        self.psiStrengthMaxFailureElement = -1;
        self.psiStrengthMaxFailureSingularityIndicator = 0.0;
        self.psiStrengthMaxFailureIsSingularity = 1.0;
        self.psiStrengthLocalStress = np.asarray(
            result['resin_stress'],
            dtype=float
        ).copy();
        self.psiStrengthGradientNorm = 0.0;
        self.psiSingularityFailureLossValue = singularityFailureValue;
        self.psiSingularityFailureMax = singularityFailureMax;
        self.psiSingularityFailureLocalIndex = result.get(
            'singularity_failure_local_index',
            None
        );
        self.psiSingularityFailureGradientNorm = float(
            np.sqrt(
                float(np.linalg.norm(singGradNP))**2
                + singGradDensityNorm**2
                + singGradIndicatorNorm**2
                + singGradChargeNorm**2
            )
        );
        self.psiSingularityFailureLossTorch = singularityFailureLoss;
        return (
            complianceLoss,
            compliance,
            self.psiComplianceGradientNorm,
            singularityFailureLoss
        );
    def hasActivePsiSingularityFailureEvaluation(self):
        return bool(
            getattr(self, 'psiUseSingularityFailureEvaluation', False)
        );

    #-----------------------------#
    def usePsiSingularityOnlyFailureEvaluation(self):
        return self.hasActivePsiSingularityFailureEvaluation();
    def getFiniteScalar(self, attrName, defaultValue=0.0, minValue=None):
        value = getattr(self, attrName, None);
        if(value is None):
            value = defaultValue;
        try:
            value = float(value);
        except (TypeError, ValueError):
            value = float(defaultValue);
        if(not np.isfinite(value)):
            value = float(defaultValue);
        if(minValue is not None):
            value = max(float(minValue), value);
        return value;
    def evaluateCurrentPsiAnisotropicCompliance(self, enforceSymmetry = False,
                                                eps = 1.0e-8,
                                                includeSingularityTerm = True,
                                                includeSingularityEffects = True):
        if(
            (not bool(getattr(self, 'psiUseAnisotropicCompliance', False)))
            or (getattr(self, 'psiAnisotropicFE', None) is None)
        ):
            return None;
        thetaElem, elemGradNorm = self.computePsiElementFiberAngles(
            self.xy,
            enforceSymmetry=enforceSymmetry,
            eps=eps,
            createGraph=False,
            includeSingularityTerm=includeSingularityTerm
        );
        result = self.psiAnisotropicFE.solve(
            self.psiComplianceDensityField,
            thetaElem.detach().cpu().numpy().reshape(-1),
            penal=self.psiCompliancePenal,
            density_floor=self.psiComplianceDensityFloor,
            singularity_indicator=(
                self.updatePsiAnisotropicSingularityIndicator()
                if(bool(includeSingularityEffects))
                else None
            ),
        );
        return float(result['compliance']);

    #-----------------------------#
    def evaluateCurrentPsiSingularityFailure(
            self, enforceSymmetry = False, eps = 1.0e-8):
        if(
            (not self.hasActivePsiSingularityFailureEvaluation())
            or (getattr(self, 'psiAnisotropicFE', None) is None)
        ):
            return None;

        thetaElem, elemGradNorm = self.computePsiElementFiberAngles(
            self.xy,
            enforceSymmetry=enforceSymmetry,
            eps=eps,
            createGraph=False
        );
        (
            _complianceLoss,
            compliance,
            _complianceGradNorm,
            _singularityFailureLoss
        ) = self.psiComplianceWithSingularityFailureLoss(
            thetaElem,
            densityTensor=None,
            eps=eps,
        );
        localIndex = np.asarray(
            getattr(self, 'psiSingularityFailureLocalIndex', []),
            dtype=float
        ).reshape(-1);
        return {
            'compliance': float(compliance),
            'loss': float(getattr(self, 'psiSingularityFailureLossValue', 0.0)),
            'max_failure_index': float(
                getattr(self, 'psiSingularityFailureMax', 0.0)
            ),
            'local_failure_index': localIndex.copy(),
            'resin_von_mises_failure_index': np.asarray(
                getattr(self, 'psiStrengthFailureIndex', []),
                dtype=float
            ).reshape(-1).copy(),
            'result': getattr(self, 'psiLastStrengthResult', None),
        };

    #-----------------------------#
    def trainPsiField(self, psiSettings, stressDensity = None):
        psiSettings = dict(psiSettings);
        psiSettings = {
            **get_psi_singularity_settings(),
            **psiSettings,
        };
        _validate_topology_coupled_psi_settings(psiSettings);
        self.psiGateInactiveHardChargeSingularityIndicator = False;
        psiNnSettings = {
            name: psiSettings[name]
            for name in ('numLayers', 'numNeuronsPerLyr')
            if name in psiSettings
        };
        learningRate = float(psiSettings.get('learningRate', 1.0e-3));
        singularityCoordinateLearningRate = float(
            psiSettings.get('singularityCoordinateLearningRate', 1.0)
        );
        singularityChargeLearningRate = float(
            psiSettings.get(
                'singularityChargeLearningRate',
                psiSettings.get('singularitySignLearningRate', 2.0e-1)
            )
        );
        minLearningRate = float(
            psiSettings.get('minLR', psiSettings.get('minLearningRate', 1e-5))
        );
        numEpochs = max(0, int(psiSettings.get('numEpochs', 2000)));
        maxNumEpochs = max(
            numEpochs,
            int(
                psiSettings.get(
                    'maxNumEpochs',
                    psiSettings.get('maxPsiEpochs', numEpochs)
                )
            )
        );
        stiffnessComplianceEarlyStopTolValue = psiSettings.get(
            'stiffnessComplianceEarlyStopRelTol',
            psiSettings.get('complianceEarlyStopRelTol', 1.0e-3)
        );
        stiffnessComplianceEarlyStopRelTol = (
            0.0 if(stiffnessComplianceEarlyStopTolValue is None)
            else float(stiffnessComplianceEarlyStopTolValue)
        );
        stiffnessComplianceEarlyStopWindow = max(
            2,
            int(
                psiSettings.get(
                    'stiffnessComplianceEarlyStopWindow',
                    psiSettings.get('complianceEarlyStopWindow', 10)
                )
            )
        );
        stiffnessSingularityFailureStopThresholdValue = psiSettings.get(
            'stiffnessSingularityFailureStopThreshold',
            psiSettings.get('singularityFailureStopThreshold', 1.0)
        );
        stiffnessSingularityFailureStopThreshold = (
            0.0
            if(stiffnessSingularityFailureStopThresholdValue is None)
            else float(stiffnessSingularityFailureStopThresholdValue)
        );
        adaptiveConstraintWeightStartEpoch = max(
            0,
            int(
                psiSettings.get(
                    'adaptiveConstraintWeightStartEpoch',
                    300
                )
            )
        );
        adaptiveConstraintWeightUpdateInterval = max(
            1,
            int(
                psiSettings.get(
                    'adaptiveConstraintWeightUpdateInterval',
                    50
                )
            )
        );
        adaptiveConstraintWeightUpdateIncrement = max(
            0.0,
            float(
                psiSettings.get(
                    'adaptiveConstraintWeightUpdateIncrement',
                    0.5
                )
            )
        );
        eps = float(psiSettings.get('eps', 1e-8));
        lambdaIncrement = float(psiSettings.get('lambdaIncrement', 0.5));
        lambda1Max = float(psiSettings.get('lambda1Max', 0.5));
        self.psiCurvatureLossWeight = max(
            0.0,
            float(psiSettings.get('curvatureLossWeight', 0.0))
        );
        lambdaCurvature = self.psiCurvatureLossWeight;
        self.psiCurvatureUseDensityWeight = bool(
            psiSettings.get('curvatureUseDensityWeight', True)
        );
        self.psiCurvatureLimit = max(
            0.0,
            float(
                psiSettings.get(
                    'curvatureLimit',
                    psiSettings.get('curvatureThreshold', 0.1)
                )
            )
        );
        self.psiCurvatureCheckLimit = max(
            0.0,
            float(
                psiSettings.get(
                    'curvatureCheckLimit',
                    psiSettings.get(
                        'curvatureConstraintLimit',
                        0.2
                    )
                )
            )
        );
        self.psiCurvaturePenaltyPower = max(
            2.0,
            float(psiSettings.get('curvaturePenaltyPower', 8.0))
        );
        self.psiCurrentLocalMaxCurvature = float('nan');
        enforceSymmetry = bool(
            self.symXAxis.get('isOn', False) or self.symYAxis.get('isOn', False)
        );
        schedulerPatience = int(
            psiSettings.get('SchedulePatience', psiSettings.get('schedulerPatience', 20))
        );
        schedulerFactor = float(
            psiSettings.get('ScheduleFactor', psiSettings.get('schedulerFactor', 0.5))
        );
        schedulerStartEpoch = int(
            psiSettings.get('ScheduleStartEpoch', psiSettings.get('schedulerStartEpoch', 100))
        );
        gradClipNorm = float(psiSettings.get('gradClipNorm', 1.0));
        printEvery = int(psiSettings.get('printEvery', 100));
        singularityCoordinateFreezeAfterEpoch = int(
            psiSettings.get('singularityCoordinateFreezeAfterEpoch', -1)
        );
        self.psiSpacing = float(psiSettings.get('spacing', 2.0));
        if(self.psiSpacing <= 0.0):
            raise ValueError('psi spacing must be positive.');
        self.psiTargetGradNorm = 1.0/self.psiSpacing;
        self.psiOmega0 = 2.0*np.pi/self.psiSpacing;
        self.psiSpaceUseSingularityMask = bool(
            psiSettings.get(
                'spaceUseSingularityMask',
                psiSettings.get('psiSpaceUseSingularityMask', True)
            )
        );
        self.psiSpaceDetachSingularityMask = bool(
            psiSettings.get(
                'spaceDetachSingularityMask',
                psiSettings.get('psiSpaceDetachSingularityMask', True)
            )
        );
        self.psiTrainSettings = dict(psiSettings);
        self.psiEnforceSymmetry = enforceSymmetry;
        self.psiUseLinearBaseField = bool(
            psiSettings.get(
                'useLinearBaseField',
                psiSettings.get('psiUseLinearBaseField', True)
            )
        );
        # The initial field axis is part of each example (modules/examples.py).
        self.psiLinearBaseAxis = str(self.FE.bc['linearBaseAxis']).strip().lower();
        if(self.psiLinearBaseAxis not in ('x', 'y')):
            raise ValueError('linearBaseAxis must be "x" or "y".');
        self.psiLinearBaseScale = float(
            psiSettings.get(
                'linearBaseScale',
                psiSettings.get('psiLinearBaseScale', self.psiTargetGradNorm)
            )
        );
        self.psiPhaseOffset = float(
            psiSettings.get(
                'psiPhaseOffset',
                psiSettings.get(
                    'linearBaseOffset',
                    psiSettings.get('psiLinearBaseOffset', 0.5)
                )
            )
        );
        self.initializePsiAnisotropicComplianceObjective(
            psiSettings,
            densityField=stressDensity
        );
        stiffnessComplianceEarlyStopOn = (
            self.psiUseAnisotropicStructuralObjective
            and (stiffnessComplianceEarlyStopRelTol > 0.0)
            and (maxNumEpochs > numEpochs)
        );
        stiffnessSingularityFailureStopOn = (
            stiffnessComplianceEarlyStopOn
            and (stiffnessSingularityFailureStopThreshold > 0.0)
            and (float(getattr(self, 'psiSingularityFailureLossWeight', 0.0)) > 0.0)
            and self.hasActivePsiSingularityFailureEvaluation()
            and self.hasPsiSingularityElementMaterial()
        );
        if(not stiffnessComplianceEarlyStopOn):
            maxNumEpochs = numEpochs;
        jointOptimizationRequested = bool(
            psiSettings.get('jointOptimization', False)
        );
        self.psiJointOptimization = bool(
            jointOptimizationRequested
            and self.psiUseAnisotropicStructuralObjective
        );
        if(jointOptimizationRequested and (not self.psiJointOptimization)):
            raise ValueError(
                'Joint structural optimization requires an active '
                'anisotropic compliance objective.'
            );
        if(self.psiJointOptimization):
            print("Optimizing topology density and paths together.");
        else:
            print("Optimizing paths on a fixed topology; the density field stays unchanged.");
        self.psiJointDensityVolumeLossTolerance = max(
            0.0,
            float(psiSettings.get('jointVolumeLossTolerance', 0.0))
        );
        self.psiJointDensityVolumeCheckTolerance = max(
            0.0,
            float(
                psiSettings.get(
                    'jointVolumeCheckTolerance',
                    psiSettings.get(
                        'jointVolumeConstraintTolerance',
                        psiSettings.get('jointDensityVolumeTolerance', 1.0e-2)
                    )
                )
            )
        );
        if(self.psiJointOptimization):
            if(getattr(self, 'topNet', None) is None):
                raise ValueError(
                    'Joint topology-toolpath optimization requires topNet.'
                );
            self.psiJointDensityLearningRate = float(
                psiSettings.get(
                    'jointDensityLearningRate',
                    psiSettings.get('densityLearningRate', 5.0e-3)
                )
            );
            self.psiJointDensityVolumeLossWeight = max(
                0.0,
                float(
                    psiSettings.get(
                        'jointVolumePenaltyWeight',
                        psiSettings.get('jointDensityVolumePenaltyWeight', 10.0)
                    )
                )
            );
            self.psiJointDensityVolumeWarmupEpochs = max(
                0,
                int(
                    psiSettings.get(
                        'jointVolumePenaltyWarmupEpochs',
                        psiSettings.get('jointDensityVolumeWarmupEpochs', 0)
                    )
                )
            );
            self.psiJointInitializeDensityUniform = bool(
                psiSettings.get('jointInitializeDensityUniform', True)
            );
            if(self.psiJointInitializeDensityUniform):
                initializedDensity = self.initializeTopNetUniformDensity(
                    self.desiredVolumeFraction
                );
                print(
                    "Joint topology density is initialized uniformly; "
                    f"rho0={float(initializedDensity):.3f}."
                );
            with torch.no_grad():
                initialDensityTensor = self.computeCurrentTopologyDensityTensor();
                stressDensity = self.updateJointDensityStateFromTensor(
                    initialDensityTensor
                );
            self.psiComplianceDensityMode = 'joint_topnet';
            print(
                "Joint topology-toolpath optimization is on; "
                f"topology density lr={self.psiJointDensityLearningRate:.3e}, "
                f"target volume={float(self.desiredVolumeFraction):.3f}, "
                f"volume_penalty={self.psiJointDensityVolumeLossWeight:.3e}, "
                f"volume_loss_tolerance="
                f"{self.psiJointDensityVolumeLossTolerance:.3e}, "
                f"volume_check_tolerance="
                f"{self.psiJointDensityVolumeCheckTolerance:.3e}, "
                f"initial volume={self.psiJointDensityVolumeFraction:.3f}."
            );
        initialPsiDensityField = getattr(self, 'psiComplianceDensityField', None);
        if(initialPsiDensityField is None):
            initialPsiDensityField = stressDensity;
        if(initialPsiDensityField is None):
            initialPsiDensityField = getattr(self, 'density', None);
        if(initialPsiDensityField is not None):
            initialPsiDensityField = np.asarray(
                initialPsiDensityField,
                dtype=float
            ).reshape(-1);
            if(initialPsiDensityField.size == self.FE.numElems):
                self.psiInitialComplianceDensityField = self.clipDensityField(
                    initialPsiDensityField
                ).copy();
        if(adaptiveConstraintWeightUpdateIncrement > 0.0):
            print(
                "Psi adaptive constraint-loss weighting is on for singularity "
                "failure, separation, curvature, and density volume; "
                f"first check at iter {adaptiveConstraintWeightStartEpoch}, "
                f"then every {adaptiveConstraintWeightUpdateInterval} iterations, "
                "increase each violated constraint's weight by "
                f"{adaptiveConstraintWeightUpdateIncrement:.6g}."
            );
        if(stiffnessComplianceEarlyStopOn):
            print(
                "Psi stiffness compliance early stopping is on; "
                f"min_epochs={numEpochs}, max_epochs={maxNumEpochs}, "
                f"window={stiffnessComplianceEarlyStopWindow}, "
                "stop C_err < "
                f"{100.0*stiffnessComplianceEarlyStopRelTol:.2f}%."
            );
        self.psiExcludeDensityVoids = bool(
            psiSettings.get(
                'psiExcludeDensityVoids',
                psiSettings.get('excludeDensityVoids', True)
            )
        );
        self.psiDensityVoidThreshold = max(
            0.0,
            float(
                psiSettings.get(
                    'psiDensityVoidThreshold',
                    psiSettings.get('densityVoidThreshold', 0.1)
                )
            )
        );

        self.updateMaterialDensityStateFromElementDensity(
            self.density if(stressDensity is None) else stressDensity
        );

        self.psiSingularities = self.buildPsiSingularities(psiSettings);
        def currentPsiSingularityCount():
            singularities = getattr(self, 'psiSingularities', None);
            if(singularities is None):
                return 0;
            try:
                return len(singularities);
            except TypeError:
                return 0;

        self.initializePsiSingularityParameters(psiSettings);
        stiffnessSingularityFailureStopOn = (
            stiffnessSingularityFailureStopOn
            and (currentPsiSingularityCount() > 0)
        );
        stiffnessSingularitySeparationStopOn = (
            stiffnessComplianceEarlyStopOn
            and (currentPsiSingularityCount() > 1)
            and (
                float(getattr(self, 'psiSingularitySeparationLossWeight', 0.0))
                > 0.0
            )
            and (
                float(getattr(
                    self,
                    'psiSingularitySeparationCheckMinDistance',
                    0.0
                )) > 0.0
            )
        );
        stiffnessCurvatureStopOn = (
            stiffnessComplianceEarlyStopOn
            and (float(getattr(self, 'psiCurvatureLossWeight', 0.0)) > 0.0)
            and (float(getattr(self, 'psiCurvatureCheckLimit', 0.0)) > 0.0)
        );
        if(stiffnessComplianceEarlyStopOn and stiffnessSingularityFailureStopOn):
            print(
                "Psi stiffness stopping also requires all singularity "
                "failure indices at or below "
                f"{stiffnessSingularityFailureStopThreshold:.6g}."
        );
        if(stiffnessSingularitySeparationStopOn):
            print(
                "Psi stiffness stopping also requires active-singularity "
                "minimum distance >= "
                f"{float(self.psiSingularitySeparationCheckMinDistance):.6g}."
            );
        if(stiffnessCurvatureStopOn):
            print(
                "Psi stiffness stopping also requires maximum curvature <= "
                f"{float(self.psiCurvatureCheckLimit):.6g}."
            );
        self.updatePsiAnisotropicSingularityIndicator(report=True);

        self.psiNet = PsiNet(psiNnSettings, inputDim=2).to(self.device);
        if(bool(psiSettings.get('zeroInitializeOutput', True)) and hasattr(self.psiNet, 'outLayer')):
            with torch.no_grad():
                self.psiNet.outLayer.weight.zero_();
                self.psiNet.outLayer.bias.zero_();
        if(bool(getattr(self, 'psiUseLinearBaseField', False))):
            orientationText = 'horizontal isolines' if(self.psiLinearBaseAxis == 'y') else 'vertical isolines';
            offsetText = (
                f", phase_offset={self.psiPhaseOffset:.6g}"
                if(abs(float(getattr(self, 'psiPhaseOffset', 0.0))) > 0.0)
                else ""
            );
            print(
                "Psi linear base field is on; "
                f"psi_base={self.psiLinearBaseAxis}/{1.0/max(abs(self.psiLinearBaseScale), 1.0e-12):.6g}, "
                f"{orientationText}{offsetText}; psiNet starts as a zero residual."
            );
        psiParamGroups = [
            {'params': self.psiNet.parameters(), 'lr':learningRate, 'name':'psi_net'}
        ];
        if(bool(getattr(self, 'psiJointOptimization', False))):
            psiParamGroups.append(
                {
                    'params': self.topNet.parameters(),
                    'lr': self.psiJointDensityLearningRate,
                    'name': 'topology_density'
                }
            );
        if(self.hasTrainablePsiSingularityCoordinates()):
            psiParamGroups.append(
                {
                    'params': [self.psiSingularityCoordsParam],
                    'lr':singularityCoordinateLearningRate,
                    'name':'singularity_coordinates'
                }
            );
        if(self.hasTrainablePsiSingularityCharges()):
            psiParamGroups.append(
                {
                    'params': [self.psiSingularityChargeLogitsParam],
                    'lr':singularityChargeLearningRate,
                    'name':'singularity_charges'
                }
            );
        self.psiOptimizer = optim.Adam(psiParamGroups);
        self.psiScheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.psiOptimizer, mode='min', factor=schedulerFactor,
            patience=schedulerPatience, min_lr=minLearningRate
        );
        print(
            "Psi LR scheduler is on; ReduceLROnPlateau monitors total loss after "
            f"epoch>{schedulerStartEpoch}, factor={schedulerFactor:.3g}, "
            f"patience={schedulerPatience}, min_lr={minLearningRate:.3e}."
        );
        if(self.hasTrainablePsiSingularityCoordinates()):
            coordinateFreezeText = (
                "no coordinate freeze"
                if(singularityCoordinateFreezeAfterEpoch < 0)
                else f"freeze after epoch {singularityCoordinateFreezeAfterEpoch}"
            );
            densityVoidText = "";
            if(bool(getattr(self, 'psiSingularityAvoidDensityVoids', False))):
                densityVoidText = (
                    f"; density void threshold="
                    f"{float(getattr(self, 'psiSingularityDensityVoidThreshold', 0.3)):.3f}, "
                    f"void clearance="
                    f"{float(getattr(self, 'psiSingularityDensityVoidMargin', 0.0)):.3f}"
                );
            print(
                "Psi singularity coordinates are trainable; "
                f"coordinate lr={singularityCoordinateLearningRate:.3e}; "
                f"{coordinateFreezeText}"
                f"{densityVoidText}."
            );
        if(self.hasTrainablePsiSingularityCharges()):
            print(
                "Psi singularity charges are trainable; "
                f"charge lr={singularityChargeLearningRate:.3e}; "
                f"q_init_abs={self.psiSingularityChargeInitialMagnitude:.3f}; "
                f"q_threshold={self.psiSingularityChargeThreshold:.3f}; "
                "q_k=1-2*sigmoid(a_k), mirror charges remain opposite."
            );
        print(
            "Shared spatial integration uses the element-center "
            "sampling for L_space, L_curvature, and L_volume."
        );
        if(lambdaCurvature > 0.0):
            limitText = (
                f", loss_limit={self.psiCurvatureLimit:.3e}, "
                f"check_limit={self.psiCurvatureCheckLimit:.3e}, "
                "aggregation=pmean, "
                f"p={self.psiCurvaturePenaltyPower:.1f}"
                if(self.psiCurvatureLimit > 0.0)
                else ", no threshold"
            );
            densityText = (
                ", density-weighted"
                if(bool(getattr(self, 'psiCurvatureUseDensityWeight', False)))
                else ""
            );
            print(
                "Psi background-field iso-contour curvature loss is on; "
                f"curvature_weight={lambdaCurvature:.3e}{limitText}"
                f"{densityText}."
            );
        if(enforceSymmetry):
            activeAxes = [];
            if(bool(self.symYAxis.get('isOn', False))):
                activeAxes.append(f"x={float(self.symYAxis['midPt']):.3f}");
            if(bool(self.symXAxis.get('isOn', False))):
                activeAxes.append(f"y={float(self.symXAxis['midPt']):.3f}");
            axisText = ', '.join(activeAxes) if(len(activeAxes) > 0) else 'none';
            print(
                "Psi hard symmetry is on; using input-coordinate symmetry mapping "
                f"mode=smooth_squared (axes={axisText})."
            );
        nodeXY = self.xyNode;
        numNodes = nodeXY.shape[0];
        initialTrainNodeIdx = self.getPsiTrainingNodeIndices(nodeXY);
        if(initialTrainNodeIdx.shape[0] == 0):
            raise ValueError(
                'No psi training nodes remain after excluding density-void regions. '
                'Lower psiDensityVoidThreshold.'
            );
        if(getattr(self, 'psiTrainingDensityVoidNodeCount', 0) > 0):
            print(
                "Psi training excludes "
                f"{self.psiTrainingDensityVoidNodeCount} / {numNodes} nodes in density voids "
                f"(rho <= {self.psiDensityVoidThreshold:.3f})."
            );

        if(bool(getattr(self, 'psiUseAnisotropicCompliance', False))):
            self.psiInitialCompliance = self.evaluateCurrentPsiAnisotropicCompliance(
                enforceSymmetry=enforceSymmetry,
                eps=eps,
                includeSingularityTerm=False,
                includeSingularityEffects=False
            );
            if(self.psiComplianceReference is None):
                self.psiComplianceReference = max(abs(self.psiInitialCompliance), float(eps));

        lambda1 = 0.0;
        # Only the last two windows of compliance values are needed for the
        # stiffness convergence check.
        recentCompliance = deque(maxlen=2*stiffnessComplianceEarlyStopWindow);

        def snapshotPsiOptimizerParameters():
            snapshot = [];
            for group in self.psiOptimizer.param_groups:
                for param in group.get('params', []):
                    if(param is not None):
                        snapshot.append((param, param.detach().clone()));
            return snapshot;

        def restorePsiOptimizerParameters(snapshot):
            with torch.no_grad():
                for param, value in snapshot:
                    param.copy_(value);

        for epoch in range(maxNumEpochs + 1):
            isFinalLossEval = (epoch >= maxNumEpochs);
            scheduleEpoch = min(epoch, max(maxNumEpochs - 1, 0));
            parameterSnapshot = snapshotPsiOptimizerParameters();
            self.psiOptimizer.zero_grad();
            jointDensityTensor = None;
            jointDensityVolumeFraction = np.nan;
            if(bool(getattr(self, 'psiJointOptimization', False))):
                jointDensityTensor = self.computeCurrentTopologyDensityTensor();
                self.updateJointDensityStateFromTensor(jointDensityTensor);
                jointDensityVolumeFraction = float(self.psiJointDensityVolumeFraction);
            trainNodeIdx = self.getPsiTrainingNodeIndices(nodeXY);
            if(trainNodeIdx.numel() == 0):
                raise ValueError('No training nodes remain in the material domain.');

            useComplianceObjective = bool(
                getattr(self, 'psiUseAnisotropicCompliance', False)
            );
            xBatch = nodeXY[trainNodeIdx,:].clone().detach();
            gradNorm = None;
            if(not useComplianceObjective):
                xBatch.requires_grad_(True);
                psi = self.computePsiValue(xBatch, enforceSymmetry=enforceSymmetry);
                gradPsi = grad(psi.sum(), xBatch, create_graph=True, retain_graph=True)[0];
                psiX = gradPsi[:,0];
                psiY = gradPsi[:,1];
                gradNormSq = psiX*psiX + psiY*psiY;
                gradNorm = torch.sqrt(gradNormSq + eps);

            thetaElem = None;
            elemGradNorm = None;
            if(useComplianceObjective):
                thetaElem, elemGradNorm = self.computePsiElementFiberAngles(
                    self.xy,
                    enforceSymmetry=enforceSymmetry,
                    eps=eps,
                    createGraph=True
                );
            if(useComplianceObjective):
                LSpace = self.psiSpacingLoss(elemGradNorm, points=self.xy, eps=eps);
            else:
                LSpace = self.psiSpacingLoss(gradNorm, points=xBatch, eps=eps);
            lambda1 = min(float(scheduleEpoch + 1)*lambdaIncrement, lambda1Max);
            lambdaCompliance = self.getFiniteScalar(
                'psiComplianceLossWeight',
                0.0,
                minValue=0.0
            );
            lambdaSingularityFailureMax = self.getFiniteScalar(
                'psiSingularityFailureLossWeight',
                0.0,
                minValue=0.0
            );
            lambdaSingularityFailure = lambdaSingularityFailureMax;
            hasSingularityFailureTargets = (
                self.hasPsiSingularityElementMaterial()
                and (currentPsiSingularityCount() > 0)
            );
            if(
                (lambdaSingularityFailure > 0.0)
                and self.usePsiSingularityOnlyFailureEvaluation()
                and (not hasSingularityFailureTargets)
            ):
                lambdaSingularityFailure = 0.0;
            LCompliance = None;
            LSingularityFailure = None;
            complianceValue = 0.0;
            complianceGradNorm = 0.0;
            useCombinedComplianceSingularityFailure = (
                bool(getattr(self, 'psiUseAnisotropicCompliance', False))
                    and self.hasActivePsiSingularityFailureEvaluation()
                and self.usePsiSingularityOnlyFailureEvaluation()
                and hasSingularityFailureTargets
            );
            if(bool(getattr(self, 'psiUseAnisotropicCompliance', False))):
                if(useCombinedComplianceSingularityFailure):
                    (
                        LCompliance,
                        complianceValue,
                        complianceGradNorm,
                        LSingularityFailure
                    ) = self.psiComplianceWithSingularityFailureLoss(
                        thetaElem,
                        densityTensor=(
                            jointDensityTensor
                            if bool(getattr(self, 'psiJointOptimization', False))
                            else None
                        ),
                        eps=eps
                    );
                else:
                    complianceDensityTensor = (
                        jointDensityTensor
                        if bool(getattr(self, 'psiJointOptimization', False))
                        else None
                    );
                    LCompliance, complianceValue, complianceGradNorm = (
                        self.psiAnisotropicComplianceLoss(
                            thetaElem,
                            densityTensor=complianceDensityTensor,
                            eps=eps
                        )
                    );
            if(
                (lambdaSingularityFailure > 0.0)
                and self.hasActivePsiSingularityFailureEvaluation()
            ):
                LSingularityFailure = getattr(
                    self,
                    'psiSingularityFailureLossTorch',
                    None
                );
                if(LSingularityFailure is None):
                    LSingularityFailure = torch.zeros(
                        (),
                        device=self.device,
                        dtype=torch.float32
                    );
            coordinateFrozenThisEpoch = (
                self.hasTrainablePsiSingularityCoordinates()
                and (singularityCoordinateFreezeAfterEpoch >= 0)
                and ((scheduleEpoch + 1) > singularityCoordinateFreezeAfterEpoch)
            );
            lambdaCurvature = self.getFiniteScalar(
                'psiCurvatureLossWeight',
                0.0,
                minValue=0.0
            );
            LCurvature = torch.zeros((), device=self.device, dtype=torch.float32);
            self.psiCurrentLocalMaxCurvature = float('nan');
            if(lambdaCurvature > 0.0):
                LCurvature = self.psiIsoContourCurvatureLoss(
                    self.xy,
                    enforceSymmetry=enforceSymmetry,
                    eps=eps,
                );
            lambdaChargeTernaryMax = float(
                getattr(self, 'psiSingularityChargeTernaryLossWeight', 0.0)
            );
            lambdaChargeTernaryInitial = float(
                getattr(self, 'psiSingularityChargeTernaryLossInitialWeight', 0.0)
            );
            chargeTernaryWarmupEpochs = int(
                psiSettings.get(
                    'singularityChargeTernaryLossWarmupEpochs',
                    psiSettings.get(
                        'singularityChargeBinaryLossWarmupEpochs',
                        100
                    )
                )
            );
            chargeTernaryStartEpoch = max(
                0,
                int(
                    psiSettings.get(
                        'singularityChargeTernaryLossStartEpoch',
                        psiSettings.get('singularityChargeBinaryLossStartEpoch', 300)
                    )
                )
            );
            if(scheduleEpoch < chargeTernaryStartEpoch):
                lambdaChargeTernary = lambdaChargeTernaryInitial;
            elif(chargeTernaryWarmupEpochs > 0):
                chargeTernaryRamp = min(
                    1.0,
                    float(scheduleEpoch - chargeTernaryStartEpoch + 1)
                    /float(chargeTernaryWarmupEpochs)
                );
                lambdaChargeTernary = (
                    lambdaChargeTernaryInitial
                    + chargeTernaryRamp*(
                        lambdaChargeTernaryMax - lambdaChargeTernaryInitial
                    )
                );
            else:
                lambdaChargeTernary = lambdaChargeTernaryMax;
            chargeLossActive = (
                self.hasTrainablePsiSingularityCharges()
                and (
                    abs(lambdaChargeTernaryMax) > 0.0
                    or abs(lambdaChargeTernaryInitial) > 0.0
                )
            );
            if(chargeLossActive):
                LChargeTernary = self.psiSingularityChargeTernaryLoss(eps=eps);
            else:
                LChargeTernary = torch.zeros(
                    (),
                    device=self.device,
                    dtype=torch.float32
                );
            lambdaSeparation = self.getFiniteScalar(
                'psiSingularitySeparationLossWeight',
                0.0,
                minValue=0.0
            );
            separationMinDistance = self.getFiniteScalar(
                'psiSingularitySeparationMinDistance',
                0.0,
                minValue=0.0
            );
            LSeparation = torch.zeros((), device=self.device, dtype=torch.float32);
            separationLossActive = (
                self.hasTrainablePsiSingularityCoordinates()
                and (not coordinateFrozenThisEpoch)
                and (lambdaSeparation > 0.0)
                and (separationMinDistance > 0.0)
            );
            if(separationLossActive):
                LSeparation = self.psiSingularitySeparationLoss(eps=eps);
            loss = self.psiTotalLoss(
                lambda1, LSpace,
                lambdaCompliance=lambdaCompliance,
                LCompliance=LCompliance,
                lambdaSingularityFailure=lambdaSingularityFailure,
                LSingularityFailure=LSingularityFailure,
                lambdaCurvature=lambdaCurvature,
                LCurvature=LCurvature,
                lambdaChargeTernary=lambdaChargeTernary,
                LChargeTernary=LChargeTernary,
                lambdaSeparation=lambdaSeparation,
                LSeparation=LSeparation
            );
            LDensityVolume = torch.zeros((), device=self.device, dtype=torch.float32);
            lambdaDensityVolume = 0.0;
            if(bool(getattr(self, 'psiJointOptimization', False))):
                designDensity = jointDensityTensor;
                volumeLossUpperBound = max(
                    float(self.desiredVolumeFraction)
                    + float(
                        getattr(self, 'psiJointDensityVolumeLossTolerance', 0.0)
                    ),
                    float(eps)
                );
                volumeConstraint = (
                    torch.mean(designDensity)/volumeLossUpperBound
                    - 1.0
                );
                # Treat the target volume as an upper bound.  A linear hinge
                # keeps a non-vanishing correction gradient whenever the
                # current density volume exceeds that bound.
                LDensityVolume = torch.relu(volumeConstraint);
                lambdaDensityVolumeMax = self.getFiniteScalar(
                    'psiJointDensityVolumeLossWeight',
                    0.0,
                    minValue=0.0
                );
                volumeWarmupEpochs = max(
                    0,
                    int(getattr(self, 'psiJointDensityVolumeWarmupEpochs', 0) or 0)
                );
                if(volumeWarmupEpochs > 0):
                    volumeRamp = min(
                        1.0,
                        float(scheduleEpoch + 1)/float(volumeWarmupEpochs)
                    );
                    lambdaDensityVolume = lambdaDensityVolumeMax*volumeRamp;
                else:
                    lambdaDensityVolume = lambdaDensityVolumeMax;
                loss = loss + lambdaDensityVolume*LDensityVolume;
                self.psiJointDensityVolumeLoss = float(
                    LDensityVolume.detach().cpu().item()
                );
                self.psiJointDensityVolumeLambda = float(lambdaDensityVolume);
            if(not bool(torch.isfinite(loss).detach().cpu().item())):
                restorePsiOptimizerParameters(parameterSnapshot);
                self.psiOptimizer.zero_grad();
                print(
                    "Psi early stop: non-finite total loss encountered at "
                    f"iter {epoch}; restored previous finite parameters."
                );
                break;
            groupLrs = {
                group.get('name', str(idx)): group['lr']
                for idx, group in enumerate(self.psiOptimizer.param_groups)
            };
            lrNow = groupLrs.get('psi_net', self.psiOptimizer.param_groups[0]['lr']);
            densityLrNow = groupLrs.get('topology_density', None);
            coordLrNow = groupLrs.get('singularity_coordinates', None);
            chargeLrNow = groupLrs.get('singularity_charges', None);
            recentCompliance.append(float(complianceValue));
            densityGradNorm = float('nan');
            complianceConvergenceError = float('nan');
            complianceConverged = False;
            densityVolumeCheckTolerance = max(
                0.0,
                self.getFiniteScalar(
                    'psiJointDensityVolumeCheckTolerance',
                    5.0e-4
                )
            );
            densityVolumeUpperBound = (
                float(self.desiredVolumeFraction) + densityVolumeCheckTolerance
            );
            densityVolumeFeasible = (
                (not bool(getattr(self, 'psiJointOptimization', False)))
                or (
                    np.isfinite(float(jointDensityVolumeFraction))
                    and float(jointDensityVolumeFraction) <= densityVolumeUpperBound
                )
            );
            complianceWindow = max(1, int(stiffnessComplianceEarlyStopWindow));
            recentComplianceValues = np.asarray(recentCompliance, dtype=float).reshape(-1);
            if(recentComplianceValues.size >= 2*complianceWindow):
                previousComplianceLoss = recentComplianceValues[
                    -2*complianceWindow:-complianceWindow
                ];
                recentComplianceLoss = recentComplianceValues[-complianceWindow:];
                if(
                    np.all(np.isfinite(previousComplianceLoss))
                    and np.all(np.isfinite(recentComplianceLoss))
                ):
                    denominator = max(
                        abs(float(np.sum(recentComplianceLoss))),
                        float(eps)
                    );
                    complianceConvergenceError = (
                        float(np.sum(np.abs(recentComplianceLoss - previousComplianceLoss)))
                        / denominator
                    );
                    complianceConverged = (
                        complianceConvergenceError < stiffnessComplianceEarlyStopRelTol
                    );

            stiffnessSingularityFailureStopValue = float('nan');
            stiffnessSingularityFailureConverged = (
                not stiffnessSingularityFailureStopOn
            );
            if(stiffnessSingularityFailureStopOn):
                stiffnessSingularityFailureStopValue, _ = (
                    self.computePsiSingularityFailureStopValue()
                );
                stiffnessSingularityFailureConverged = (
                    _psi_failure_stop_satisfied(
                        stiffnessSingularityFailureStopValue,
                        stiffnessSingularityFailureStopThreshold
                    )
                );

            stiffnessSingularityMinDistance = float('nan');
            stiffnessSingularitySeparationConverged = (
                not stiffnessSingularitySeparationStopOn
            );
            if(stiffnessSingularitySeparationStopOn):
                stiffnessSingularityMinDistance = (
                    self.computeActivePsiSingularityMinDistance()
                );
                activeSingularityCount = self.computeActivePsiSingularityCount();
                stiffnessSingularitySeparationConverged = (
                    activeSingularityCount <= 1
                    or (
                        np.isfinite(stiffnessSingularityMinDistance)
                        and stiffnessSingularityMinDistance
                        >= float(self.psiSingularitySeparationCheckMinDistance)
                    )
                );

            stiffnessCurvatureMax = float(
                getattr(self, 'psiCurrentLocalMaxCurvature', float('nan'))
            );
            stiffnessCurvatureConverged = not stiffnessCurvatureStopOn;
            if(stiffnessCurvatureStopOn):
                stiffnessCurvatureConverged = (
                    np.isfinite(stiffnessCurvatureMax)
                    and stiffnessCurvatureMax
                    <= float(self.psiCurvatureCheckLimit)
                );

            stiffnessStopCandidate = _psi_stiffness_stop_candidate(
                stiffnessComplianceEarlyStopOn,
                epoch,
                numEpochs,
                complianceConverged,
                stiffnessSingularityFailureConverged,
                densityVolumeFeasible,
                stiffnessSingularitySeparationConverged,
                stiffnessCurvatureConverged
            );
            projectedSingularityFailureStopValue = None;
            if(
                stiffnessStopCandidate
                and stiffnessSingularityFailureStopOn
                and bool(getattr(self, 'psiOptimizeSingularityCharges', False))
                and bool(
                    psiSettings.get(
                        'singularityChargeHardThresholdAfterTraining',
                        True
                    )
                )
            ):
                projectedSingularityFailureStopValue = (
                    self.evaluateProjectedPsiSingularityFailureStopValue(
                        enforceSymmetry=enforceSymmetry,
                        eps=eps
                    )
                );
                stiffnessSingularityFailureStopValue = float(
                    projectedSingularityFailureStopValue
                );
                stiffnessSingularityFailureConverged = (
                    _psi_failure_stop_satisfied(
                        stiffnessSingularityFailureStopValue,
                        stiffnessSingularityFailureStopThreshold
                    )
                );
                stiffnessStopCandidate = (
                    stiffnessStopCandidate
                    and stiffnessSingularityFailureConverged
                );
                if(stiffnessSingularityFailureConverged):
                    # Keep the accepted terminal state in the same hard-charge
                    # representation that was used by the convergence check.
                    self.finalizePsiSingularityCharges_();
                elif(
                    (epoch % max(1, printEvery) == 0)
                    or self.shouldCheckPsiAdaptiveConstraintWeights(
                        epoch,
                        startEpoch=adaptiveConstraintWeightStartEpoch,
                        interval=adaptiveConstraintWeightUpdateInterval,
                        increment=adaptiveConstraintWeightUpdateIncrement
                    )
                ):
                    print(
                        "Psi stop deferred after hard charge projection: "
                        "projected max singularity FI="
                        f"{stiffnessSingularityFailureStopValue:.6g} is above "
                        f"{stiffnessSingularityFailureStopThreshold:.6g}; "
                        "restored continuous charges and continuing optimization."
                    );

            if(stiffnessStopCandidate):
                break;


            if(isFinalLossEval):
                break;

            adaptiveConstraintWeightChecks = [];
            if(
                self.shouldCheckPsiAdaptiveConstraintWeights(
                    epoch,
                    startEpoch=adaptiveConstraintWeightStartEpoch,
                    interval=adaptiveConstraintWeightUpdateInterval,
                    increment=adaptiveConstraintWeightUpdateIncrement
                )
            ):
                if(
                    lambdaSingularityFailureMax > 0.0
                    and self.hasActivePsiSingularityFailureEvaluation()
                    and currentPsiSingularityCount() > 0
                ):
                    if(projectedSingularityFailureStopValue is not None):
                        failureMetric = float(
                            projectedSingularityFailureStopValue
                        );
                    else:
                        failureMetric, _ = (
                            self.computePsiSingularityFailureStopValue()
                        );
                    adaptiveConstraintWeightChecks.append((
                        'psiSingularityFailureLossWeight',
                        failureMetric,
                        float(
                            getattr(
                                self,
                                'psiSingularityFailureCheckLimit',
                                1.0
                            )
                        ),
                        'at_most'
                    ));

                if(
                    separationLossActive
                    and separationMinDistance > 0.0
                ):
                    adaptiveConstraintWeightChecks.append((
                        'psiSingularitySeparationLossWeight',
                        self.computeActivePsiSingularityMinDistance(),
                        float(
                            getattr(
                                self,
                                'psiSingularitySeparationCheckMinDistance',
                                separationMinDistance
                            )
                        ),
                        'at_least'
                    ));

                if(
                    lambdaCurvature > 0.0
                    and float(
                        getattr(self, 'psiCurvatureCheckLimit', 0.0)
                    ) > 0.0
                ):
                    adaptiveConstraintWeightChecks.append((
                        'psiCurvatureLossWeight',
                        float(
                            getattr(
                                self,
                                'psiCurrentLocalMaxCurvature',
                                float('nan')
                            )
                        ),
                        float(self.psiCurvatureCheckLimit),
                        'at_most'
                    ));

                if(bool(getattr(self, 'psiJointOptimization', False))):
                    adaptiveConstraintWeightChecks.append((
                        'psiJointDensityVolumeLossWeight',
                        float(jointDensityVolumeFraction),
                        float(densityVolumeUpperBound),
                        'at_most'
                    ));

            loss.backward();
            if(
                self.hasTrainablePsiSingularityCoordinates()
                and coordinateFrozenThisEpoch
                and (self.psiSingularityCoordsParam.grad is not None)
            ):
                self.psiSingularityCoordsParam.grad.zero_();
            densityParamsForGrad = [];
            if(bool(getattr(self, 'psiJointOptimization', False))):
                densityParamsForGrad = list(self.topNet.parameters());
            if(gradClipNorm > 0):
                paramsToClip = list(self.psiNet.parameters());
                paramsToClip.extend(densityParamsForGrad);
                if(self.hasTrainablePsiSingularityCoordinates()):
                    paramsToClip.append(self.psiSingularityCoordsParam);
                if(self.hasTrainablePsiSingularityCharges()):
                    paramsToClip.append(self.psiSingularityChargeLogitsParam);
                gradNorm = torch.nn.utils.clip_grad_norm_(paramsToClip, gradClipNorm);
            else:
                paramsToClip = list(self.psiNet.parameters());
                paramsToClip.extend(densityParamsForGrad);
                if(self.hasTrainablePsiSingularityCoordinates()):
                    paramsToClip.append(self.psiSingularityCoordsParam);
                if(self.hasTrainablePsiSingularityCharges()):
                    paramsToClip.append(self.psiSingularityChargeLogitsParam);
                gradNorm = torch.zeros((), device=self.device, dtype=torch.float32);
            gradFinite = bool(torch.isfinite(torch.as_tensor(gradNorm)).detach().cpu().item());
            if(gradFinite):
                for param in paramsToClip:
                    if(param is None or param.grad is None):
                        continue;
                    if(not bool(torch.all(torch.isfinite(param.grad)).detach().cpu().item())):
                        gradFinite = False;
                        break;
            if(bool(getattr(self, 'psiJointOptimization', False))):
                densityGradSq = 0.0;
                for param in densityParamsForGrad:
                    if(param is None or param.grad is None):
                        continue;
                    densityGradSq += float(
                        torch.sum(param.grad.detach()*param.grad.detach()).cpu().item()
                    );
                densityGradNorm = float(np.sqrt(densityGradSq));
            if(not gradFinite):
                restorePsiOptimizerParameters(parameterSnapshot);
                self.psiOptimizer.zero_grad();
                print(
                    "Psi early stop: non-finite gradient encountered at "
                    f"iter {epoch}; restored previous finite parameters."
                );
                break;
            self.psiOptimizer.step();
            if(bool(getattr(self, 'psiJointOptimization', False))):
                with torch.no_grad():
                    updatedDensityTensor = self.computeCurrentTopologyDensityTensor();
                    self.updateJointDensityStateFromTensor(updatedDensityTensor);
            try:
                self.projectPsiSingularityCoordinates_();
            except NoFeasiblePsiSingularityMaterialError:
                restorePsiOptimizerParameters(parameterSnapshot);
                if(bool(getattr(self, 'psiJointOptimization', False))):
                    with torch.no_grad():
                        restoredDensityTensor = self.computeCurrentTopologyDensityTensor();
                        self.updateJointDensityStateFromTensor(restoredDensityTensor);
                self.psiOptimizer.zero_grad();
                self.finalizePsiNoFeasibleMaterialStop_();
                break;
            if(epoch > schedulerStartEpoch):
                self.psiScheduler.step(loss.detach().item());
            for(
                weightAttribute,
                metricValue,
                threshold,
                requirement
            ) in adaptiveConstraintWeightChecks:
                self.updatePsiAdaptiveConstraintWeight_(
                    epoch,
                    weightAttribute,
                    metricValue,
                    threshold,
                    requirement=requirement,
                    startEpoch=adaptiveConstraintWeightStartEpoch,
                    interval=adaptiveConstraintWeightUpdateInterval,
                    increment=adaptiveConstraintWeightUpdateIncrement
                );

            if(epoch % max(1, printEvery) == 0):
                lrText = f"lr {lrNow:.3e}";
                if(densityLrNow is not None):
                    lrText += f", density_lr {densityLrNow:.3e}";
                if(coordLrNow is not None):
                    lrText += f", coord_lr {coordLrNow:.3e}";
                if(chargeLrNow is not None):
                    lrText += f", charge_lr {chargeLrNow:.3e}";
                curvatureText = '';
                if(lambdaCurvature > 0.0):
                    curvatureText = (
                        f", Lcurv {LCurvature.item():.4e}"
                        f" (w {lambdaCurvature*LCurvature.item():.4e})"
                    );
                chargeText = '';
                if(
                    chargeLossActive
                    or self.hasTrainablePsiSingularityCharges()
                ):
                    chargeText = (
                        f", Lq_tri {LChargeTernary.item():.4e}, "
                        f"lambda_q_tri {lambdaChargeTernary:.3e}"
                    );
                separationText = '';
                if(
                    separationLossActive
                    or float(getattr(self, 'psiSingularitySeparationLossWeight', 0.0)) > 0.0
                ):
                    separationText = (
                        f", Lsep {LSeparation.item():.4e}"
                        f" (w {lambdaSeparation*LSeparation.item():.4e}, "
                        f"d_min {float(getattr(self, 'psiSingularitySeparationMinDistance', 0.0)):.3f})"
                    );
                complianceText = '';
                if(bool(getattr(self, 'psiUseAnisotropicCompliance', False))):
                    complianceText = (
                        f", Lcomp {LCompliance.item():.4e}"
                        f" (|dC/dtheta| {float(complianceGradNorm):.3e}, "
                        f"w {lambdaCompliance:.3f})"
                    );
                singGammaText = '';
                if(lambdaSingularityFailure > 0.0):
                    singGammaValue = (
                        0.0
                        if(LSingularityFailure is None)
                        else float(LSingularityFailure.item())
                    );
                    singGammaText = (
                        f", Lsing_gamma {singGammaValue:.4e}"
                        f" (max {float(getattr(self, 'psiSingularityFailureMax', 0.0)):.4e}, "
                        f"limit {float(getattr(self, 'psiSingularityFailureLimit', 0.9)):.3f}, "
                        f"|grad| {float(getattr(self, 'psiSingularityFailureGradientNorm', 0.0)):.3e}, "
                        f"w {lambdaSingularityFailure:.3f})"
                    );
                densityText = '';
                if(bool(getattr(self, 'psiJointOptimization', False))):
                    densityText = (
                        f", Vrho {float(jointDensityVolumeFraction):.4f}"
                        f", Lvol {LDensityVolume.item():.4e}"
                        f" (w_vol {lambdaDensityVolume:.3e}, "
                        f"|dC/drho| {self.getFiniteScalar('psiComplianceDensityGradientNorm', 0.0):.3e}, "
                        f"|dL/drho_net| {densityGradNorm:.3e})"
                    );
                print(
                    f"Psi iter {epoch:4d}, L {loss.item():.4e}, "
                    f"Lspace {LSpace.item():.4e}"
                    f"{complianceText}{densityText}"
                    f"{singGammaText}{curvatureText}"
                    f"{chargeText}"
                    f"{separationText}, "
                    f"l1 {lambda1:.3f}, {lrText}"
                );

        if(
            bool(getattr(self, 'psiOptimizeSingularityCharges', False))
            and bool(psiSettings.get('singularityChargeHardThresholdAfterTraining', True))
        ):
            self.finalizePsiSingularityCharges_();
        self.psiGateInactiveHardChargeSingularityIndicator = bool(
            getattr(self, 'psiUseHardSingularityCharges', False)
            and (getattr(self, 'psiFinalSingularityChargesTorch', None) is not None)
        );

        self.psiTrackedSingularities = self.getCurrentPsiSingularities();
        self.psiSingularities = self.getActivePsiSingularitiesFromList(
            self.psiTrackedSingularities
        );
        if(bool(getattr(self, 'psiJointOptimization', False))):
            with torch.no_grad():
                finalDensityTensor = self.computeCurrentTopologyDensityTensor();
                self.updateJointDensityStateFromTensor(finalDensityTensor);
        if(self.hasActivePsiSingularityFailureEvaluation()):
            # Final evaluation with the projected charges: compliance and gamma_k^s.
            thetaElem, elemGradNorm = self.computePsiElementFiberAngles(
                self.xy,
                enforceSymmetry=enforceSymmetry,
                eps=eps,
                createGraph=False
            );
            (
                _finalComplianceLoss,
                finalCompliance,
                _finalComplianceGradNorm,
                _finalSingularityFailureLoss
            ) = self.psiComplianceWithSingularityFailureLoss(
                thetaElem,
                densityTensor=None,
                eps=eps,
            );
            self.psiFinalCompliance = float(finalCompliance);
        elif(bool(getattr(self, 'psiUseAnisotropicCompliance', False))):
            self.psiFinalCompliance = self.evaluateCurrentPsiAnisotropicCompliance(
                enforceSymmetry=enforceSymmetry,
                eps=eps
            );


    #-----------------------------#
    def setDevice(self, overrideGPU):
        if(torch.cuda.is_available() and (overrideGPU == False) ):
            device = torch.device("cuda:0");
            print("GPU enabled")
        else:
            device = torch.device("cpu")
        return device;

    #-----------------------------#
    def applyTopologySymmetry(self, x):
        # Preserve the density network's mirror coordinates independently of psi.
        xv = (
            self.symYAxis['midPt'] + torch.abs(x[:,0] - self.symYAxis['midPt'])
            if(self.symYAxis['isOn']) else x[:,0]
        );
        yv = (
            self.symXAxis['midPt'] + torch.abs(x[:,1] - self.symXAxis['midPt'])
            if(self.symXAxis['isOn']) else x[:,1]
        );
        return torch.transpose(torch.stack((xv, yv)), 0, 1);

    #-----------------------------#
    def applySymmetry(self, x):
        def smoothFold(coord, midPt, lower, upper):
            halfSpan = max(float(midPt) - float(lower), float(upper) - float(midPt), 1.0e-12);
            delta = coord - float(midPt);
            return float(midPt) + (delta*delta)/halfSpan;

        if(self.symYAxis['isOn']):
            xv = smoothFold(
                x[:,0],
                self.symYAxis['midPt'],
                getattr(self.FE, 'bb_xmin', 0.0),
                getattr(self.FE, 'bb_xmax', self.FE.nelx*self.FE.elemSize[0])
            );
        else:
            xv = x[:,0];
        if(self.symXAxis['isOn']):
            yv = smoothFold(
                x[:,1],
                self.symXAxis['midPt'],
                getattr(self.FE, 'bb_ymin', 0.0),
                getattr(self.FE, 'bb_ymax', self.FE.nely*self.FE.elemSize[1])
            );
        else:
            yv = x[:,1];
        return torch.transpose(torch.stack((xv, yv)), 0, 1);

    #-----------------------------#
    def psiSpacingLoss(self, gradNorm, points=None, eps=1.0e-8,
                       densityWeight=None):
        return psi_spacing_loss(
            self,
            gradNorm,
            points=points,
            eps=eps,
            densityWeight=densityWeight
        );

    #-----------------------------#
    def psiSingularitySeparationLoss(self, eps=1.0e-8):
        return psi_singularity_separation_loss(self, eps=eps);

    #-----------------------------#
    def psiSingularityChargeTernaryLoss(self, eps=1.0e-8):
        charges = self.getCurrentPsiBaseSingularityCharges(
            device=self.device,
            dtype=torch.float32
        );
        if(charges.shape[0] == 0):
            return torch.zeros((), device=self.device, dtype=torch.float32);
        qSq = charges*charges;
        return torch.mean(qSq*torch.pow(1.0 - qSq, 3));

    def psiIsoContourCurvatureLoss(self, elementXY, enforceSymmetry=False,
                                   eps=1.0e-8, densityWeight=None):
        curvature, _ = self.computePsiElementIsoCurvature(
            elementXY,
            enforceSymmetry=enforceSymmetry,
            eps=eps
        );
        interiorCurvatureMagnitude = torch.abs(curvature.reshape(-1));
        if(interiorCurvatureMagnitude.numel() == 0):
            self.psiCurrentLocalMaxCurvature = float('nan');
            return torch.zeros((), device=elementXY.device, dtype=elementXY.dtype);

        providedDensityWeight = densityWeight;
        interiorDensityWeight = torch.ones_like(interiorCurvatureMagnitude);
        if(bool(getattr(self, 'psiCurvatureUseDensityWeight', True))):
            density = providedDensityWeight;
            if(density is None):
                densityField = getattr(self, 'psiComplianceDensityField', None);
                if(densityField is None):
                    densityField = getattr(self, 'density', None);
                if(densityField is not None):
                    if(torch.is_tensor(densityField)):
                        density = densityField;
                    else:
                        density = np.asarray(densityField, dtype=float).reshape(-1);
            if(density is not None):
                density = torch.as_tensor(
                    density,
                    device=interiorCurvatureMagnitude.device,
                    dtype=interiorCurvatureMagnitude.dtype
                ).detach().reshape(-1);
                if(density.numel() == interiorCurvatureMagnitude.numel()):
                    interiorDensityWeight = torch.clamp(
                        density, min=0.0, max=1.0
                    );

        finiteInteriorCurvature = interiorCurvatureMagnitude[
            torch.isfinite(interiorCurvatureMagnitude)
        ];
        self.psiCurrentLocalMaxCurvature = (
            float(torch.max(finiteInteriorCurvature).detach().item())
            if(finiteInteriorCurvature.numel() > 0)
            else float('nan')
        );
        curvatureMagnitude = interiorCurvatureMagnitude;
        densityWeight = interiorDensityWeight;

        limit = max(0.0, float(getattr(self, 'psiCurvatureLimit', 0.0)));
        power = max(2.0, float(getattr(self, 'psiCurvaturePenaltyPower', 8.0)));
        excess = torch.relu(curvatureMagnitude - limit);
        return torch.pow(
            torch.mean(densityWeight*torch.pow(excess, power)) + 1.0e-30,
            2.0/power
        );

    #-----------------------------#
    def psiTotalLoss(self, lambda1, LSpace,
                     lambdaCompliance=0.0, LCompliance=None,
                     lambdaSingularityFailure=0.0, LSingularityFailure=None,
                     lambdaCurvature=0.0, LCurvature=None,
                     lambdaChargeTernary=0.0, LChargeTernary=None,
                     lambdaSeparation=0.0, LSeparation=None):
        return psi_total_loss(
            self, lambda1, LSpace,
            lambdaCompliance=lambdaCompliance,
            LCompliance=LCompliance,
            lambdaSingularityFailure=lambdaSingularityFailure,
            LSingularityFailure=LSingularityFailure,
            lambdaCurvature=lambdaCurvature,
            LCurvature=LCurvature,
            lambdaChargeTernary=lambdaChargeTernary,
            LChargeTernary=LChargeTernary,
            lambdaSeparation=lambdaSeparation,
            LSeparation=LSeparation
        );
