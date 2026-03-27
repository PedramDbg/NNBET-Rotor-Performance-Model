"""
Created on Wed Jan 24 2024

@author: Pedram H. Dabaghian
"""

import numpy as np
from AMP import Rotor, OpParams
from User_module import find_chord_linear, find_twist_linear
import math

def define_rotor(var7, var8, var9, var10, var11, airfoil):
    Nb = var11                      # Number of blades
    R = 0.1                     # Rotor radius in meters
    root_cut = var10             # Root-cut as % of radius
    N_elm = 50                 # Number of blade elements
    dr = 1 / N_elm
    r = np.arange(dr/2, 1+dr/2, dr)  # spanwise positions

    sigma = var9* Nb
    taper = var8
    c_bar = find_chord_linear(sigma, Nb, taper, root_cut, r)

    twist = var7 * np.pi / 180    # in radians
    stwist = find_twist_linear(twist, root_cut, r)  # sectional twist

    rotor = Rotor(Nb, R, root_cut, N_elm, r, c_bar, stwist, airfoil)
    return rotor


#%%
def define_op_params(var1, var2, var3, var4, var5, var6):
    mtip = 0.4435721219191      # Tip Mach number
    theta0 = math.radians(var4)      # Collective pitch
    thetac = math.radians(var5)                # Cyclic pitch
    thetas = math.radians(var6)                # Shaft tilt
    rot_flag = 1                # Rotational direction: 1 -> CCW, -1 -> CW
    w = np.zeros(3)             # Angular speed of CG
    ## Define operating conditions
    mu = [var1, var2, var3] 
    
    op_params = OpParams(mtip, theta0, thetac, thetas, mu, w, rot_flag)
    return op_params