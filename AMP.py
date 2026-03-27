"""
Created on Wed Jan 24 2024

@author: Pedram H. Dabaghian
"""

import numpy as np
import math
from scipy.interpolate import interp1d
from math import pi, sqrt, sin, cos, atan2, sqrt


class Rotor:
    def __init__(self, Nb, R, root_cut, N_elm, r, c_bar, stwist, airfoil):
        self.Nb = Nb
        self.R = R
        self.root_cut = root_cut
        self.N_elm = N_elm
        self.r = np.array(r)
        self.c_bar = np.array(c_bar)
        self.stwist = np.array(stwist)
        self.airfoil = np.array(airfoil)

class OpParams:
    def __init__(self, mtip, theta0, thetac, thetas, mu, w, rot_flag):
        self.mtip = mtip
        self.theta0 = theta0
        self.thetac = thetac
        self.thetas = thetas
        self.mu = np.array(mu)
        self.w = np.array(w)
        self.rot_flag = rot_flag

def fn_interp(xeq, data):
    x = data[:, 0]
    y = data[:, 1:]
    interpolators = [interp1d(x, y[:, i], kind='linear', fill_value="extrapolate") for i in range(y.shape[1])]
    return np.array([interp(xeq) for interp in interpolators])


#%% BEMT edgewise
def bemt_edgewise(rotor, op_params):
    itermax = 100
    error_cutoff = 1e-5
    beta = 0.5
    delpsi = 10  # degrees

    dr = 1.0 / rotor.N_elm
    AR = (1 - rotor.root_cut) ** 2 / (np.sum(rotor.c_bar) * dr)
    rc = int(np.ceil(rotor.root_cut * rotor.N_elm))
    psi = np.radians(np.arange(0, 360, delpsi))  # azimuthal positions in radians

    mux, muy, muz = op_params.mu
    w1, w2, w3 = op_params.w
    mu = sqrt(mux ** 2 + muy ** 2 + muz ** 2)
    muxy = sqrt(mux ** 2 + muy ** 2)
    psi_xy = atan2(muy, mux) if muxy != 0 else 0.0

    load_sectional = np.zeros((rotor.N_elm, len(psi), 6))
    load_azimuth = np.zeros((len(psi), 6))
    load = np.zeros(6)
    check = np.zeros((rotor.N_elm, len(psi)))

    ct = 0.0
    lambda0 = 0.0
    kx = 0.0
    ky = 0.0
    iter_count = 0
    error = 1.0
    error_arr = []

    
    # for iter_count in range (itermax):
    while iter_count < itermax and error > error_cutoff:
        iter_count += 1
        for j, psi_j in enumerate(psi):
            for i in range(rc, rotor.N_elm):
                if rotor.r[i] < rotor.root_cut:
                    continue

                lambdai = lambda0 * (1 + kx * rotor.r[i] * cos(psi_j) + ky * rotor.r[i] * sin(psi_j))
                Ut = rotor.r[i] + muxy * sin(psi_j)  # Assuming w3 term is zero
                Up = lambdai - muz  # Assuming w1 and w2 terms are zero
                V = sqrt(Ut ** 2 + Up ** 2)
                phi = atan2(Up, Ut)
                theta = (rotor.stwist[i] + op_params.theta0 +
                         op_params.thetac * cos(psi_j - psi_xy) +
                         op_params.thetas * sin(psi_j - psi_xy))
                alpha = theta - phi

                cl, cd, cm = fn_interp(np.degrees(alpha), rotor.airfoil)
                cm = 0.0
                cl = cl / (1 + 1 / AR)

                dcfzr = -0.5 / pi * rotor.c_bar[i] * V ** 2 * dr * (cl * cos(phi) - cd * sin(phi))
                dcfxr = -0.5 / pi * rotor.c_bar[i] * V ** 2 * dr * (cl * sin(phi) + cd * cos(phi))
                dcfyr = 0.0

                dcmxr = rotor.r[i] * dcfzr
                dcmyr = cm * 0.0
                dcmzr = -rotor.r[i] * dcfxr

                dcfx = dcfxr * sin(psi_j) - dcfyr * cos(psi_j)
                dcfy = dcfxr * cos(psi_j) + dcfyr * sin(psi_j)
                dcfz = dcfzr

                dcmx = dcmxr * sin(psi_j) - dcmyr * cos(psi_j)
                dcmy = dcmxr * cos(psi_j) + dcmyr * sin(psi_j)
                dcmz = dcmzr

                load_sectional[i, j, 0] = dcfx
                load_sectional[i, j, 1] = dcfy * op_params.rot_flag
                load_sectional[i, j, 2] = dcfz
                load_sectional[i, j, 3] = dcmx * op_params.rot_flag
                load_sectional[i, j, 4] = dcmy
                load_sectional[i, j, 5] = dcmz * op_params.rot_flag
                check[i, j] = cl

        load_azimuth = np.sum(load_sectional, axis=0)
        # load_azimuth = load_azimuth[0,:,:]
        load = np.mean(load_azimuth, axis=0)

        ct_old = ct
        ct = -load[2] * rotor.Nb
        lambda0_old = lambda0

        if iter_count == 1:
            lambda0_new = sqrt(0.5 * (sqrt(mu ** 4 + ct ** 2) - mu ** 2))
        else:
            denom = sqrt(muxy ** 2 + (-muz + lambda0) ** 2)
            lambda0_new = 0.5 * ct / denom if denom != 0 else 0.0

        lambda0 = lambda0_old + beta * (lambda0_new - lambda0_old)

        chi = math.atan2(muxy, -muz + lambda0) if muxy != 0 else 0.0
        kx = (15 * pi / 23) * np.tan(chi / 2)

        error = abs((ct - ct_old) / ct * 100) if ct != 0 else 0.0
        error_arr.append(error)
        
        # if (error < error_cutoff):
        #     break

    dcm_xy = np.array([
        [cos(psi_xy), sin(psi_xy), 0],
        [-sin(psi_xy), cos(psi_xy), 0],
        [0, 0, 1]
    ])
    force = np.array([load[0], load[1], load[2]])
    moment = np.array([load[3], load[4], load[5]])
    force2 = force @ dcm_xy 
    moment2 = moment @ dcm_xy  
    load2 = np.concatenate((force2, moment2))

    check = lambda0_old
    
    return check, load2



#%%
def nnbet_v8(rotor, op_params, lambda0):
    delpsi = 10  # degrees

    dr = 1.0 / rotor.N_elm
    AR = (1 - rotor.root_cut) ** 2 / (np.sum(rotor.c_bar) * dr)
    rc = int(np.ceil(rotor.root_cut * rotor.N_elm))
    psi = np.radians(np.arange(0, 360, delpsi))  # azimuthal positions in radians

    mux, muy, muz = op_params.mu
    w1, w2, w3 = op_params.w
    mu = sqrt(mux ** 2 + muy ** 2 + muz ** 2)
    muxy = sqrt(mux ** 2 + muy ** 2)
    psi_xy = atan2(muy, mux) if muxy != 0 else 0.0

    load_sectional = np.zeros((rotor.N_elm, len(psi), 6))
    load_azimuth = np.zeros((len(psi), 6))
    load = np.zeros(6)
    check = np.zeros((rotor.N_elm, len(psi)))
  
    # define other parameters relating to lambda0
    chi = math.atan2(math.sqrt(mux**2 + muy**2), -muz+lambda0)
    kx = (15*math.pi/23)*math.tan(chi/2)
    ky = 0

    for j, psi_j in enumerate(psi):
        for i in range(rc, rotor.N_elm):
            if rotor.r[i] < rotor.root_cut:
                continue

            lambdai = lambda0 * (1 + kx * rotor.r[i] * cos(psi_j) + ky * rotor.r[i] * sin(psi_j))
            Ut = rotor.r[i] + muxy * sin(psi_j)  # Assuming w3 term is zero
            Up = lambdai - muz  # Assuming w1 and w2 terms are zero
            V = sqrt(Ut ** 2 + Up ** 2)
            phi = atan2(Up, Ut)
            theta = (rotor.stwist[i] + op_params.theta0 +
                     op_params.thetac * cos(psi_j - psi_xy) +
                     op_params.thetas * sin(psi_j - psi_xy))
            alpha = theta - phi

            cl, cd, cm = fn_interp(np.degrees(alpha), rotor.airfoil)
            cm = 0.0
            cl = cl / (1 + 1 / AR)

            dcfzr = -0.5 / pi * rotor.c_bar[i] * V ** 2 * dr * (cl * cos(phi) - cd * sin(phi))
            dcfxr = -0.5 / pi * rotor.c_bar[i] * V ** 2 * dr * (cl * sin(phi) + cd * cos(phi))
            dcfyr = 0.0

            dcmxr = rotor.r[i] * dcfzr
            dcmyr = cm * 0.0
            dcmzr = -rotor.r[i] * dcfxr

            dcfx = dcfxr * sin(psi_j) - dcfyr * cos(psi_j)
            dcfy = dcfxr * cos(psi_j) + dcfyr * sin(psi_j)
            dcfz = dcfzr

            dcmx = dcmxr * sin(psi_j) - dcmyr * cos(psi_j)
            dcmy = dcmxr * cos(psi_j) + dcmyr * sin(psi_j)
            dcmz = dcmzr

            load_sectional[i, j, 0] = dcfx
            load_sectional[i, j, 1] = dcfy * op_params.rot_flag
            load_sectional[i, j, 2] = dcfz
            load_sectional[i, j, 3] = dcmx * op_params.rot_flag
            load_sectional[i, j, 4] = dcmy
            load_sectional[i, j, 5] = dcmz * op_params.rot_flag
            check[i, j] = cl

    load_azimuth = np.sum(load_sectional, axis=0)
    # load_azimuth = load_azimuth[0,:,:]
    load = np.mean(load_azimuth, axis=0)


    dcm_xy = np.array([
        [cos(psi_xy), sin(psi_xy), 0],
        [-sin(psi_xy), cos(psi_xy), 0],
        [0, 0, 1]
    ])
    force = np.array([load[0], load[1], load[2]])
    moment = np.array([load[3], load[4], load[5]])
    force2 = force @ dcm_xy 
    moment2 = moment @ dcm_xy  
    load2 = np.concatenate((force2, moment2))

    check = lambda0

    return check, load2




