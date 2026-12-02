"""
eppr_st.py

Copy of the base ASSET Ephemeris Pulsating Rotating (EPPR) Frame with a Sundman Transform Implementation.
EPPREOMs(..., sundman=False) gives the time-domain equations that eppr.EPPR is built on.

Classes
-------
    EPPR_ST_Frame :  Generic Frame Implementation in ASSET format
    EPPR_ST       :  Generic ODE implementation of the EPPR_ST_Frame in ASSET format
"""

import asset_asrl as ast
import asset_asrl.Astro.Constants as c
import numpy as np
from asset_asrl.Astro.DataReadWrite import ReadCopernicusFile
from asset_asrl.Astro.Extensions.CR3BPFrame import CR3BPFrame
from asset_asrl.Astro.SpiceRead import GetEphemTraj2, PoleVector, SpiceFrameTransform
from asset_asrl.OptimalControl import ODEBase

BProps = c.SpiceBodyProps

norm = np.linalg.norm


def normalize(x):
    """Normalize a vector.

    Parameters
    ----------
    x : array-like
        Vector to normalize

    Returns
    -------
    array-like
        Normalized vector
    """
    return np.copy(x) / norm(x)


vf = ast.VectorFunctions
oc = ast.OptimalControl
Args = vf.Arguments
Tmodes = oc.TranscriptionModes
DiffTab = ast.OptimalControl.FiniteDiffTable
InterpTab = ast.OptimalControl.LGLInterpTable


class EPPR_ST_Frame(CR3BPFrame):
    """
    Basic Frame Implementation

    Parameters
    ----------
    P1name : str
        P1 Name, e.g. 'EARTH'
    P1mu : float
        P1 Gravitational Parameter
    P2name : str
        P2 Name, e.g. 'MOON'
    P2mu : float
        P2 Gravitational Parameter
    Lstar : float
        Characteristic Length of System
    JD0 : float
        Initial Julian Date for which frame is valid
    JDF : float
        Final Julian Date for which frame is valid
    N : int
        Number of steps to evaluate Spice body data
    SpiceFrame : str
        Frame in which to evaluate Spice data, e.g. 'J2000'
    """

    def __init__(self, P1name, P1mu, P2name, P2mu, Lstar, JD0, JDF, N=3000, SpiceFrame="J2000"):

        CR3BPFrame.__init__(self, P1mu, P2mu, Lstar)

        self.P1name = P1name
        self.P2name = P2name
        self.JD0 = JD0
        self.JDF = JDF
        self.SpiceFrame = SpiceFrame
        self.P1Data = GetEphemTraj2(P1name, JD0, JDF, N, self.lstar, self.tstar, Frame=self.SpiceFrame)
        self.P2Data = GetEphemTraj2(P2name, JD0, JDF, N, self.lstar, self.tstar, Frame=self.SpiceFrame)

        self.AltBodyGTables = {}
        self.AltBodyLocFuncs = {}
        self.AltBodyMuVals = {}
        self.AltBodyNames = []

        self.CalcFrameData()
        self.P1_J2 = False
        self.P2_J2 = False

    def JD_to_NDTime(self, JD):
        """
        Convert Julian Date to Non-Dimensional Time

        Parameters
        ----------
        JD : float
            Julian Date to convert

        Returns
        -------
        float
            Non-dimensional time corresponding to the given Julian Date
        """
        if isinstance(JD, float) and (JD < self.JD0 or JD > self.JDF):
            print("Warning: Requested time falls outside frame time range")
        DeltaJD = JD - self.JD0
        return DeltaJD * 24.0 * 3600.0 / self.tstar

    def NDTime_to_JD(self, ND):
        """
        Convert Non-Dimensional Time to Julian Date

        Parameters
        ----------
        ND : float
            Non-dimensional time to convert

        Returns
        -------
        float
            Julian Date corresponding to the given non-dimensional time
        """
        DeltaJD = ND * self.tstar / (24.0 * 3600.0)
        return self.JD0 + DeltaJD

    def M_S(self, tnd):
        """
        Compute the scale factor M_S for a given non-dimensional time.

        Parameters
        ----------
        tnd : float
            Non-dimensional time

        Returns
        -------
        float
            Scale factor M_S corresponding to the given non-dimensional time
        """
        return 1.0 / (self.RTable.Interpolate(tnd)[0] * self.vstar)

    def GetDCM(self, t):
        """
        Get the Direction Cosine Matrix (DCM) for a given non-dimensional time.

        Parameters
        ----------
        t : float
            Non-dimensional time

        Returns
        -------
        np.ndarray
            3x3 Direction Cosine Matrix corresponding to the given non-dimensional time
        """
        rot = self.RotTable.Interpolate(t)
        xhat = normalize(rot[0:3])
        yhat = normalize(rot[3:6])
        zhat = normalize(rot[6:9])
        DCM = np.array([xhat, yhat, zhat]).T
        return DCM

    def NDInertial_to_EPPR(self, ITraj, axis=6):  ## assumes already ND and reffed to JD0
        """
        Convert ND Inertial frame trajectory to EPPR frame trajectory.

        Parameters
        ----------
        ITraj : list of list of float
            ND Inertial frame trajectory to convert
        axis : int, optional
            Index of the time component in the trajectory, by default 6

        Returns
        -------
        list of list of float
            EPPR frame trajectory corresponding to the given ND Inertial frame trajectory
        """

        Ptraj = []
        F = self.NDInertial_to_Frame_Func()
        for T in ITraj:
            Ptraj.append(F.compute(T[0:7]))

        return Ptraj

    def NDInertial_to_Frame_Func(self):
        """
        Generate the function to convert from ND Inertial frame to EPPR frame.

        Returns
        -------
        asset_asrl.VectorFunctions
            Function that performs the conversion from ND Inertial to EPPR frame.
        """
        args = Args(16)
        X = args.head(3)
        V = args.segment3(3)
        t = args[6]
        Xbc = args.segment3(7)
        Vbc = args.segment3(10)
        r = args[13]
        rdot = args[14]

        DCMT = vf.RowMatrix(self.RotFunc.eval(t), 3, 3)
        W = self.WFunc.eval(t)

        Xnd = (X - Xbc) / r
        Vnd = (V - Vbc) / r
        Xrot = DCMT * Xnd
        Vrot = DCMT * Vnd + vf.cross(Xrot, W) - Xrot * rdot / r

        state = vf.Stack([Xrot, Vrot, t])

        realargs = Args(7)
        t = realargs[6]
        dataargs = vf.Stack([realargs, self.BCFunc.eval(t), self.RFunc.eval(t)])
        return state.eval(dataargs)

    def EPPR_to_NDInertial(self, ITraj, axis=6):  ## assumes already ND and reffed to JD0
        """
        Convert EPPR frame trajectory to ND Inertial frame trajectory.

        Parameters
        ----------
        ITraj : list of list of float
            EPPR frame trajectory to convert
        axis : int, optional
            Index of the time component in the trajectory, by default 6

        Returns
        -------
        list of list of float
            ND Inertial frame trajectory corresponding to the given EPPR frame trajectory
        """
        Ptraj = []
        for T in ITraj:
            t = T[axis]

            p1xv = self.BCTable.Interpolate(t)[0:6]
            p1 = p1xv[0:3]
            v1 = p1xv[3:6]
            rdat = self.RTable.Interpolate(t)
            r = rdat[0]
            rdot = rdat[1]
            DCM = self.GetDCM(t)
            W = self.WTable.Interpolate(t)[0:3]

            Xrot = T[0:3]
            Vrot = T[3:6]
            Xnd = np.matmul(DCM, Xrot)
            Vnd = np.matmul(DCM, Vrot - np.cross(Xrot, W) + Xrot * rdot / r)
            Xnd = Xnd * r + p1
            Vnd = Vnd * r + v1

            State = np.zeros((7))
            State[0:3] = Xnd
            State[3:6] = Vnd
            State[6] = t
            Ptraj.append(State)

        return Ptraj

    def Frame_to_NDInertial_Func(self):
        """
        Generate the function to convert from EPPR frame to ND Inertial frame.

        Returns
        -------
        asset_asrl.VectorFunctions
            Function that performs the conversion from EPPR to ND Inertial frame.
        """
        args = Args(16)
        Xrot = args.head(3)
        Vrot = args.segment3(3)
        t = args[6]
        Xbc = args.segment3(7)
        Vbc = args.segment3(10)
        r = args[13]
        rdot = args[14]

        DCM = vf.ColMatrix(self.RotFunc.eval(t), 3, 3)
        W = self.WFunc.eval(t)

        Xnd = (DCM * Xrot) * r + Xbc
        Vnd = (DCM * (Vrot - vf.cross(Xrot, W) + Xrot * rdot / r)) * r + Vbc

        state = vf.stack([Xnd, Vnd, t])

        realargs = Args(7)
        t = realargs[6]
        dataargs = vf.stack([realargs, self.BCFunc.eval(t), self.RFunc.eval(t)])
        return state.eval(dataargs)

    def Transform_Func(self, OtherFrame):
        """
        Generate the function to transform coordinates from this EPPR frame to another EPPR frame.

        Parameters
        ----------
        OtherFrame : object
            The target EPPR frame to transform to.

        Returns
        -------
        asset_asrl.VectorFunctions
            Function that performs the transformation from this EPPR frame to the target EPPR frame.
        """
        FrameToND1 = self.Frame_to_NDInertial_Func()
        ND2ToFrame = OtherFrame.NDInertial_to_Frame_Func()

        xscale = self.lstar / OtherFrame.lstar
        vscale = self.vstar / OtherFrame.vstar

        args = Args(7)
        Xnd1 = args.head3()
        Vnd1 = args.segment3(3)
        tnd1 = args[6]

        Xnd2 = Xnd1 * xscale
        Vnd2 = Vnd1 * vscale
        tnd2 = OtherFrame.JD_to_NDTime(self.NDTime_to_JD(tnd1))

        ND1toND2 = vf.stack([Xnd2, Vnd2, tnd2])

        return (ND2ToFrame.eval(ND1toND2)).eval(FrameToND1)

    def GetSpiceBodyEPPRTraj(self, Name, N):
        """
        Get the trajectory of a SPICE body in the EPPR frame.

        Parameters
        ----------
        Name : str
            Name of the SPICE body.
        N : int
            Number of points in the trajectory.

        Returns
        -------
        list of list of float
            Trajectory of the SPICE body in the EPPR frame.
        """
        ITraj = GetEphemTraj2(Name, self.JD0, self.JDF, N, self.lstar, self.tstar, Frame=self.SpiceFrame)
        return self.NDInertial_to_EPPR(ITraj)

    def GetSpiceBodyTraj(self, Name, N):
        """
        Get the trajectory of a SPICE body in the EPPR frame.

        Parameters
        ----------
        Name : str
            Name of the SPICE body.
        N : int
            Number of points in the trajectory.

        Returns
        -------
        list of list of float
            Trajectory of the SPICE body in the EPPR frame.
        """
        ITraj = GetEphemTraj2(Name, self.JD0, self.JDF, N, self.lstar, self.tstar, Frame=self.SpiceFrame)
        return self.NDInertial_to_EPPR(ITraj)

    def GetSpiceBodyTable(self, Name, N):
        """
        Get the interpolation table for a SPICE body in the EPPR frame.

        Parameters
        ----------
        Name : str
            Name of the SPICE body.
        N : int
            Number of points in the trajectory.

        Returns
        -------
        InterpTab
            Interpolation table for the SPICE body trajectory in the EPPR frame.
        """
        Traj = self.GetSpiceBodyTraj(Name, N)
        return InterpTab(6, Traj, N + 1)

    def Test(self, Name, N):
        """
        Test the conversion between ND inertial and EPPR frames for a SPICE body.

        Parameters
        ----------
        Name : str
            Name of the SPICE body.
        N : int
            Number of points in the trajectory.

        Returns
        -------
        list of list of float
            Trajectory of the SPICE body in the EPPR frame after conversion.
        """
        ITraj = GetEphemTraj2(Name, self.JD0, self.JDF, N, self.lstar, self.tstar, Frame=self.SpiceFrame)
        RTraj = self.NDInertial_to_EPPR(ITraj)
        ITraj2 = self.EPPR_to_NDInertial(RTraj)
        epf = self.NDInertial_to_Frame_Func()
        ipf = self.Frame_to_NDInertial_Func()
        for i in range(0, len(ITraj)):
            print(max(abs(ITraj[i] - ITraj2[i])))
            RT = epf.compute(ITraj[i])
            IT = ipf.compute(RTraj[i])
            print(max(abs(RTraj[i] - RT)))
            print(max(abs(ITraj[i] - IT)))
        return self.NDInertial_to_EPPR(ITraj)

    def AddSpiceBody(self, Name, mu=None, N=5000):
        """
        Add a SPICE body to the EPPR frame with optional gravitational parameter.

        Parameters
        ----------
        Name : str
            Name of the SPICE body.
        mu : float, optional
            Gravitational parameter of the SPICE body, by default None.
        N : int, optional
            Number of points in the trajectory, by default 5000.
        """

        Mu = BProps[Name]["Mu"] if mu is None else np.copy(mu)
        ETraj = self.GetSpiceBodyEPPRTraj(Name, N)
        GTraj = []
        for T in ETraj:
            X = np.zeros(4)
            X[3] = T[6]
            X[0:3] = T[0:3]
            GTraj.append(X)
        self.AltBodyGTables[Name] = InterpTab(3, GTraj, len(GTraj))
        self.AltBodyLocFuncs[Name] = oc.InterpFunction_3(self.AltBodyGTables[Name]).vf()

        self.AltBodyMuVals[Name] = Mu / self.mustar
        self.AltBodyNames.append(Name)

    def AddSpiceBodies(self, Names, N=5000):
        """
        Add multiple SPICE bodies to the EPPR frame.

        Parameters
        ----------
        Names : list of str
            Names of the SPICE bodies.
        N : int, optional
            Number of points in the trajectory, by default 5000.
        """
        for Name in Names:
            self.AddSpiceBody(Name, N=N)

    def GetPoleVectors(self, Name, N=6000):
        """
        Get the pole vectors for a given SPICE body in the EPPR frame.

        Parameters
        ----------
        Name : str
            Name of the SPICE body.
        N : int, optional
            Number of points in the trajectory, by default 6000.

        Returns
        -------
        array_like
            Pole vectors for the SPICE body in the EPPR frame.
        """
        Poles = PoleVector(Name, self.SpiceFrame, self.JD0, self.JDF, N, self.tstar)
        for P in Poles:
            t = P[3]
            DCM = self.GetDCM(t)
            P[0:3] = np.matmul(DCM.T, P[0:3])
        return Poles

    def Add_P2_J2Effect(self, J2c=None, RadP2=None):
        """
        Add the J2 effect for the primary body P2.

        Parameters
        ----------
        J2c : float, optional
            J2 coefficient of P2, by default None.
        RadP2 : float, optional
            Radius of P2, by default None.
        """
        if J2c is None:
            J2c = BProps[self.P2name]["J2"]
        if RadP2 is None:
            RadP2 = BProps[self.P2name]["Radius"]

        self.P2_Rad = RadP2 / self.lstar
        self.P2_J2 = J2c
        self.P2_PoleVectors = self.GetPoleVectors("IAU_" + self.P2name, len(self.P2Data))
        self.P2_PoleFunc = oc.InterpFunction_3(oc.LGLInterpTable(3, self.P2_PoleVectors, len(self.P2Data))).vf()

    def Add_P1_J2Effect(self, J2c=None, RadP1=None):
        """
        Add the J2 effect for the primary body P1.

        Parameters
        ----------
        J2c : float, optional
            J2 coefficient of P1, by default None.
        RadP1 : float, optional
            Radius of P1, by default None.
        """
        if J2c is None:
            J2c = BProps[self.P1name]["J2"]
        if RadP1 is None:
            RadP1 = BProps[self.P1name]["Radius"]
        self.P1_Rad = RadP1 / self.lstar
        self.P1_J2 = J2c
        self.P1_PoleVectors = self.GetPoleVectors("IAU_" + self.P1name, len(self.P1Data))
        self.P1_PoleFunc = oc.InterpFunction_3(oc.LGLInterpTable(3, self.P1_PoleVectors, len(self.P1Data))).vf()

    def EPPREOMs(
        self, r, v, t, otherGaccs=(), otherAccs=(), otherEOMs=(), ActiveAltBodies="All", Enable_J2=False, sundman=True
    ):
        """
        Compute the equations of motion for the EPPR model.

        Parameters
        ----------
        r : array_like
            Position vector.
        v : array_like
            Velocity vector.
        t : float
            Time.
        otherGaccs : list, optional
            Additional gravitational accelerations, by default [].
        otherAccs : list, optional
            Additional accelerations, by default [].
        otherEOMs : list, optional
            Additional equations of motion, by default [].
        ActiveAltBodies : str or list of str, optional
            "All" to include every added alternate body, or a list of alternate body names, by default "All".
        Enable_J2 : bool, optional
            Enable J2 effect, by default False.
        sundman : bool, optional
            Sundman-transformed equations (derivatives with respect to s, dt/ds = |r - P2|, time appended as a
            state), by default True; False gives the time-domain equations [v, acc] (EPPR).

        Returns
        -------
        array_like
            Stacked array of velocity, acceleration, and ST (sundman), or of velocity and acceleration.
        """
        otherGaccs, otherAccs, otherEOMs = list(otherGaccs), list(otherAccs), list(otherEOMs)
        ST = vf.norm(r - self.P2)

        Gscale = self.GscaleFunc.eval(t)
        Rscale = self.RscaleFunc.eval(t)
        Vscale = self.VscaleFunc.eval(t)
        BCacc = self.BCaccFunc.eval(t)
        W = self.WFunc.eval(t)
        Wdot = self.WdotFunc.eval(t)

        g1 = r.normalized_power3(-self.P1, (self.mu - 1.0))
        g2 = r.normalized_power3(-self.P2, (-self.mu))

        GravTerms = [g1, g2] + otherGaccs

        Names = self.AltBodyNames if ActiveAltBodies == "All" else ActiveAltBodies
        for Name in Names:
            rBody = self.AltBodyLocFuncs[Name].eval(t)
            muBody = self.AltBodyMuVals[Name]
            GravTerms.append((rBody - r).normalized_power3() * (muBody))

        Grav = vf.Sum(GravTerms) * Gscale

        if Enable_J2:
            otherAccs += self.J2_ACC(r, t)

        RelVec = r
        wtemp = vf.Sum([(-2.0) * v, Vscale * RelVec, vf.cross(RelVec, W)])
        Wacc = vf.cross(W, wtemp)
        Wdotacc = vf.cross(RelVec, Wdot)
        Pulseacc1 = (RelVec) * Rscale
        Pulseacc2 = (v) * Vscale
        acc = vf.sum([Grav, Wacc, Wdotacc, BCacc, Pulseacc1, Pulseacc2] + otherAccs)
        if not sundman:
            return vf.stack([v, acc] + otherEOMs)
        return vf.stack([v * ST, acc * ST, ST] + otherEOMs)

    def J2_ACC(self, r, t):
        """
        Compute the J2 acceleration for the given position and time.

        Parameters
        ----------
        r : array_like
            Position vector.
        t : float
            Time.

        Returns
        -------
        list
            List containing the J2 acceleration, if applicable.
        """
        J2Accs = []
        j2sc = self.AccscaleFunc.eval(t) ** 5

        if self.P2_J2:
            NP2 = self.P2_PoleFunc.eval(t)  # .normalized()
            RP2 = r - self.P2
            Scale = 0.5 * (self.mu) * self.P2_J2 * (self.P2_Rad) ** 2  # noqa: F841
            dotterm = (vf.dot(RP2.normalized(), NP2)) ** 2

            t1 = (15.0 * dotterm - 3.0) * RP2.normalized_power5()  # noqa: F841
            t2 = -6.0 * vf.dot(RP2.normalized_power5(), NP2) * NP2  # noqa: F841
            # J2Accs.append(Scale*( t1 + t2))

            j2func = ast.Astro.J2Cartesian((self.mu), self.P2_J2, self.P2_Rad)

            J2Accs.append(j2func(RP2, NP2))

        if self.P1_J2:
            NP2 = self.P1_PoleFunc.eval(t)  # .normalized()
            RP2 = r - self.P1
            # Scale = 0.5 * (1 - self.mu) * self.P1_J2 * (self.P1_Rad) ** 2
            dotterm = (vf.dot(RP2.normalized(), NP2)) ** 2

            # t1 = (15.0 * dotterm - 3.0) * RP2.normalized_power5()
            # t2 = -6.0 * vf.dot(RP2.normalized_power5(), NP2) * NP2

            # J2Accs.append(Scale*( t1 + t2))

            j2func = ast.Astro.J2Cartesian((1 - self.mu), self.P1_J2, self.P1_Rad)

            J2Accs.append(j2func(RP2, NP2))

        if len(J2Accs) > 0:
            return [vf.Sum(J2Accs) * j2sc]
        else:
            return []

    def Copernicus_to_Frame(self, Filename, center="P2", SpiceFrame="J2000", Folder="Data"):
        """
        Convert Copernicus file data to the model's frame.

        Parameters
        ----------
        Filename : str
            Name of the Copernicus file.
        center : str, optional
            Center body, by default "P2".
        SpiceFrame : str, optional
            Spice reference frame, by default "J2000".
        Folder : str, optional
            Folder containing the Copernicus file, by default "Data".

        Returns
        -------
        list
            Trajectory data in the model's frame.
        """
        data = ReadCopernicusFile(Filename, Folder)
        if center == "P2":
            Tab = self.P2Table
        elif center == "P1":
            Tab = self.P1Table
        Traj = []
        for T in data:
            X = np.zeros((7))
            TC = np.copy(T)
            if SpiceFrame != self.SpiceFrame:
                TC[0:6] = SpiceFrameTransform(SpiceFrame, self.SpiceFrame, TC[0:6], TC[7])

            tnd = self.JD_to_NDTime(TC[7])
            X[0:6] = Tab.Interpolate(tnd)[0:6]
            X[0:3] += TC[0:3] / self.lstar
            X[3:6] += TC[3:6] / self.vstar
            X[6] = tnd
            Traj.append(X)
        return self.NDInertial_to_EPPR(Traj)

    def Vector_to_Frame(self, posvel, JD, center="P2", SpiceFrame="J2000"):
        """
        Convert a position and velocity vector to the model's frame.

        Parameters
        ----------
        posvel : array_like
            Position and velocity vector.
        JD : float
            Julian Date.
        center : str, optional
            Center body, by default "P2".
        SpiceFrame : str, optional
            Spice reference frame, by default "J2000".

        Returns
        -------
        array_like
            Position and velocity vector in the model's frame.
        """
        if center == "P2":
            Tab = self.P2Table
        elif center == "P1":
            Tab = self.P1Table
        Traj = []
        X = np.zeros((7))
        TC = np.copy(posvel)
        if SpiceFrame != self.SpiceFrame:
            TC[0:6] = SpiceFrameTransform(SpiceFrame, self.SpiceFrame, posvel, JD)

        tnd = self.JD_to_NDTime(JD)
        X[0:6] = Tab.Interpolate(tnd)[0:6]
        X[0:3] += TC[0:3] / self.lstar
        X[3:6] += TC[3:6] / self.vstar
        X[6] = tnd
        Traj.append(X)
        Traj = [Traj]
        return self.NDInertial_to_EPPR(Traj[0])[0]

    def CalcFrameData(self):
        """
        Calculate various frame-related data for the model, including barycenter data,
        relative data, rotation matrices, and angular velocities.

        This method populates the following attributes:
        - BCData
        - RelData
        - RData
        - RotData
        - D1RotData
        - WData
        - BCaccData
        - GscaleData
        - VscaleData
        - RscaleData
        - AccscaleData
        """

        self.BCData = np.copy(self.P1Data)
        for i in range(0, len(self.BCData)):
            self.BCData[i][0:6] = (self.P1mu * self.P1Data[i][0:6] + self.P2mu * self.P2Data[i][0:6]) / (
                self.P1mu + self.P2mu
            )

        BCDotData = DiffTab(6, self.BCData).all_derivs(1, 4)

        self.RelData = np.copy(self.P2Data)
        for i, T in enumerate(self.RelData):
            T[0:6] = T[0:6] - self.P1Data[i][0:6]

        Rdata = [[norm(T[0:3]), T[6]] for T in self.RelData]

        Rdiff = DiffTab(1, Rdata)

        self.RData = []

        for i, Rt in enumerate(Rdata):
            R = Rt[0]
            t = Rt[1]
            Rdot = Rdiff.deriv(i, 1, 4)[0]
            Rddot = Rdiff.deriv(i, 2, 4)[0]
            self.RData.append([R, Rdot, Rddot, t])
        ###########################################
        self.RotData = []
        for i, T in enumerate(self.RelData):
            r = T[0:3]
            v = T[3:6]
            xhat = normalize(r).tolist()
            zhat = normalize(np.cross(r, v)).tolist()
            yhat = normalize(np.cross(zhat, xhat)).tolist()

            self.RotData.append(xhat + yhat + zhat + [T[6]])

        self.D1RotData = DiffTab(9, self.RotData).all_derivs(1, 4)
        self.WData = []
        self.BCaccData = []
        self.GscaleData = []
        self.VscaleData = []
        self.RscaleData = []
        self.AccscaleData = []
        for i, rot in enumerate(self.RotData):
            drot = self.D1RotData[i]
            t = rot[9]
            r = self.RData[i][0]
            rdot = self.RData[i][1]
            rddot = self.RData[i][2]

            xhat = rot[0:3]
            yhat = rot[3:6]
            zhat = rot[6:9]

            dxhat = drot[0:3]
            dyhat = drot[3:6]
            dzhat = drot[6:9]

            DCM = np.array([xhat, yhat, zhat]).T
            dDCM = np.array([dxhat, dyhat, dzhat]).T

            Omat = np.matmul(dDCM, DCM.T)

            wx = Omat[2, 1]
            wy = Omat[0, 2]
            wz = Omat[1, 0]
            w = np.array([wx, wy, wz])

            # print(w)

            W = np.zeros((4))
            W[3] = rot[9]
            W[0:3] = np.dot(DCM.T, w)

            BCacc = np.zeros((4))
            BCacc[3] = rot[9]
            BCacc[0:3] = -np.dot(DCM.T, BCDotData[i][3:6] / r)

            self.WData.append(W)
            self.BCaccData.append(BCacc)
            self.GscaleData.append([r ** (-3), t])
            self.AccscaleData.append([1 / r, t])
            self.VscaleData.append([-2.0 * rdot / r, t])
            self.RscaleData.append([-rddot / r, t])

        self.WdotData = DiffTab(3, self.WData).all_derivs(1, 4)

        ###################################################################
        self.P1Table = InterpTab(6, self.P1Data, len(self.P1Data))
        self.P2Table = InterpTab(6, self.P2Data, len(self.P2Data))
        self.BCTable = InterpTab(6, self.BCData, len(self.BCData))

        self.RotTable = InterpTab(9, self.RotData, len(self.RotData))
        self.RTable = InterpTab(3, self.RData, len(self.RData))

        self.WTable = InterpTab(3, self.WData, len(self.WData))
        self.WdotTable = InterpTab(3, self.WdotData, len(self.WdotData))
        self.BCaccTable = InterpTab(3, self.BCaccData, len(self.BCaccData))

        self.GscaleTable = InterpTab(1, self.GscaleData, len(self.GscaleData))
        self.VscaleTable = InterpTab(1, self.VscaleData, len(self.VscaleData))
        self.RscaleTable = InterpTab(1, self.RscaleData, len(self.RscaleData))
        self.AccscaleTable = InterpTab(1, self.AccscaleData, len(self.AccscaleData))

        #####################################################################
        self.RotFunc = oc.InterpFunction(self.RotTable, range(0, 9)).vf()
        self.BCFunc = oc.InterpFunction_6(self.BCTable).vf()
        self.RFunc = oc.InterpFunction_3(self.RTable).vf()
        ####################################################################

        self.WFunc = oc.InterpFunction_3(self.WTable).vf()
        self.WdotFunc = oc.InterpFunction_3(self.WdotTable).vf()
        self.BCaccFunc = oc.InterpFunction_3(self.BCaccTable).vf()

        self.GscaleFunc = oc.InterpFunction_1(self.GscaleTable).sf()
        self.VscaleFunc = oc.InterpFunction_1(self.VscaleTable).sf()
        self.RscaleFunc = oc.InterpFunction_1(self.RscaleTable).sf()
        self.AccscaleFunc = oc.InterpFunction_1(self.AccscaleTable).sf()


class EPPR_ST(ODEBase, CR3BPFrame):
    """
    Extended Pseudo-Planetary Rotating (EPPR) model with a Sundman transformation.

    This class extends the ODEBase and CR3BPFrame classes to provide a model
    for the motion of bodies in the EPPR framework, including support for
    additional accelerations, J2 effects, and alternative active bodies.
    """

    def __init__(self, Frame, ActiveAltBodies="All", Enable_J2=False):

        self.Frame = Frame
        CR3BPFrame.__init__(self, self.Frame.P1mu, self.Frame.P2mu, self.Frame.lstar)

        args = oc.ODEArguments(7, 0)
        r = args.head3()
        v = args.segment3(3)
        t = args[6]
        odeeq = self.Frame.EPPREOMs(
            r, v, t, otherGaccs=[], otherAccs=[], otherEOMs=[], ActiveAltBodies=ActiveAltBodies, Enable_J2=Enable_J2
        )
        ODEBase.__init__(self, odeeq, 7)
