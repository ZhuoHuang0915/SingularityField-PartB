import numpy as np
from scipy.sparse import coo_matrix
import cvxopt   
import cvxopt.cholmod
#-----------------------#

class FE:
    def getDMatrix(self, materialProperty):
        E= 1
        nu= materialProperty['nu'];
        k=np.array([1/2-nu/6,1/8+nu/8,-1/4-nu/12,-1/8+3*nu/8,-1/4+nu/12,-1/8-nu/8,nu/6,1/8-3*nu/8])
        KE = E/(1-nu**2)*np.array([ [k[0], k[1], k[2], k[3], k[4], k[5], k[6], k[7]],
        [k[1], k[0], k[7], k[6], k[5], k[4], k[3], k[2]],
        [k[2], k[7], k[0], k[5], k[6], k[3], k[4], k[1]],
        [k[3], k[6], k[5], k[0], k[7], k[2], k[1], k[4]],
        [k[4], k[5], k[6], k[7], k[0], k[1], k[2], k[3]],
        [k[5], k[4], k[3], k[2], k[1], k[0], k[7], k[6]],
        [k[6], k[3], k[4], k[1], k[2], k[7], k[0], k[5]],
        [k[7], k[2], k[1], k[4], k[3], k[6], k[5], k[0]] ]);
        q4ToEdof = np.array([6, 7, 4, 5, 2, 3, 0, 1], dtype=int)
        KE = KE[np.ix_(q4ToEdof, q4ToEdof)]
        return (KE); #
    #-----------------------#
    def __init__(self, mesh, matProp, bc):
        if bc['physics'] != 'Structural':
            raise ValueError('FE supports 2D structural analysis only.');
        self.mesh = mesh;
        self.matProp = matProp;
        self.bc = bc;
        self.penal = matProp['penal'];
        self.densityFloor = float(matProp['densityFloor']);
        if(
            (not np.isfinite(self.densityFloor))
            or self.densityFloor < 0.0
            or self.densityFloor >= 1.0
        ):
            raise ValueError('densityFloor must satisfy 0 <= densityFloor < 1.');

        self.numDOFPerNode = 2;
        self.Emax = matProp['E'];

        self.KE = self.getDMatrix(matProp);
        self.initializeRectangularGeometry(mesh, bc);

    #-----------------------#
    def initializeRectangularGeometry(self, mesh, bc):
        self.nelx = mesh['nelx'];
        self.nely = mesh['nely'];
        self.elemSize = mesh['elemSize'];
        self.ndof = self.numDOFPerNode*(self.nelx+1)*(self.nely+1);
        self.numElems = self.nelx*self.nely;
        self.fixed = bc['fixed'];
        self.free = np.setdiff1d(np.arange(self.ndof),self.fixed);
        self.f = bc['force'];

        self.elemNodes = np.zeros((self.numElems, 4));
        for elx in range(self.nelx):
            for ely in range(self.nely):
                el = ely+elx*self.nely;
                n1=(self.nely+1)*elx+ely
                n2=(self.nely+1)*(elx+1)+ely
                self.elemNodes[el,:] = np.array([n1+1, n2+1, n2, n1]); # = [TL, TR, BR, BL]
        self.elemNodes = self.elemNodes.astype(int)

        self.edofMat=np.zeros((self.nelx*self.nely,4*self.numDOFPerNode),dtype=int);
        for elx in range(self.nelx):
            for ely in range(self.nely):
                el = ely+elx*self.nely
                n1=(self.nely+1)*elx+ely
                n2=(self.nely+1)*(elx+1)+ely
                # [TLx, TLy, TRx, TRy, BRx, BRy, BLx, BLy]
                self.edofMat[el,:]=np.array([2*n1+2, 2*n1+3, 2*n2+2, 2*n2+3,2*n2, 2*n2+1, 2*n1, 2*n1+1]);
        self.edofMat = self.edofMat.astype(int)

        self.nodeXY = np.zeros((int(self.ndof/self.numDOFPerNode),2));
        ctr = 0;
        for i in range(self.nelx+1):
            for j in range(self.nely+1):
                self.nodeXY[ctr,0] = self.elemSize[0]*i;
                self.nodeXY[ctr,1] = self.elemSize[1]*j;
                ctr += 1;

        self.elemCenters = self.generatePointsRectangularDomain();

        self.iK = np.kron(self.edofMat,np.ones((4*self.numDOFPerNode,1))).flatten()
        self.jK = np.kron(self.edofMat,np.ones((1,4*self.numDOFPerNode))).flatten()

        self.bb_xmin,self.bb_xmax,self.bb_ymin,self.bb_ymax = 0.,self.nelx*self.elemSize[0],0., self.nely*self.elemSize[1];

    #-----------------------#
    def generatePoints(self, res):
        xy = self.generatePointsRectangularDomain(res);
        return xy;
   #-----------------------#
    def generatePointsRectangularDomain(self,  resolution = 1): # generate points in elements
        resolution = int(resolution);
        if(resolution <= 0):
            raise ValueError('resolution must be positive.');
        ctr = 0;
        xy = np.zeros((resolution*self.nelx*resolution*self.nely,2));

        for i in range(resolution*self.nelx):
            for j in range(resolution*self.nely):
                xy[ctr,0] = self.elemSize[0]*(i + 0.5)/resolution;
                xy[ctr,1] = self.elemSize[1]*(j + 0.5)/resolution;
                ctr += 1;

        return xy;

    def solve(self, density):
        density = np.asarray(density, dtype=float).reshape(-1);
        if(density.size != self.numElems):
            raise ValueError(f'density size mismatch: expected {self.numElems}, got {density.size}.');
        self.densityField = density;
        self.u=np.zeros((self.ndof,1));

        clippedDensity = np.clip(density, 0.0, 1.0);
        densityScale = (
            self.densityFloor
            + (1.0 - self.densityFloor)*clippedDensity**self.penal
        );
        sK=((self.KE.flatten()[np.newaxis]).T*(densityScale*self.Emax)).flatten(order='F')

        K = coo_matrix((sK,(self.iK,self.jK)),shape=(self.ndof,self.ndof)).tocsc()

        K = self.deleterowcol(K,self.fixed,self.fixed).tocoo()

        K = cvxopt.spmatrix(K.data,K.row.astype(int),K.col.astype(int))
        B = cvxopt.matrix(self.f[self.free,0])
        cvxopt.cholmod.linsolve(K,B)
        self.u[self.free,0]=np.array(B)[:,0];

        n = 4*self.numDOFPerNode;
        self.Jelem = (np.dot(self.u[self.edofMat].reshape(self.numElems,n),
                    self.KE.reshape(n,n)) *                     self.u[self.edofMat].reshape(self.numElems,n) ).sum(1);
        return self.u, self.Jelem;
    #-----------------------#
    def deleterowcol(self, A, delrow, delcol):
        # Assumes that matrix is in symmetric csc form !
        m = A.shape[0]
        keep = np.delete (np.arange(0, m), delrow)
        A = A[keep, :]
        keep = np.delete (np.arange(0, m), delcol)
        A = A[:, keep]
        return A
    #-----------------------#
