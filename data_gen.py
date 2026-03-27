"""
Created on Wed Jan 24 2024

@author: Pedram H. Dabaghian
"""

# libraries
import time
import numpy as np
from functions import export_data
from AMP import bemt_edgewise
from set_global import *
from inputs import define_rotor, define_op_params
import time
from ann_inp import *
import pandas as pd
import sys

#%% call features
var1  = var_mat[:, 0]  # mu_x
var2  = var_mat[:, 1]  # mu_y
var3  = var_mat[:, 2]  # mu_z
var4  = var_mat[:, 3]  # theta_0
var5  = var_mat[:, 4]  # theta_c
var6  = var_mat[:, 5]  # theta_s
var7  = var_mat[:, 6]  # twist
var8  = var_mat[:, 7]  # taper
var9  = var_mat[:, 8]  # sigma/Nb
var10 = var_mat[:, 9]  # root-cut/R
var11 = var_mat[:, 10] # Nb

lam0_vec = []
load_6dim = [[] for _ in range(len(var_mat))]

airfoil = np.loadtxt("./data_airfoil/naca4412_500k_full.dat")

start_time_bemt = time.time() 
for i in range(len(var_mat)):
    print('i_bemt =', i)
    rotor = define_rotor(var7[i], var8[i], var9[i], var10[i], var11[i], airfoil)
    op_params = define_op_params(var1[i], var2[i], var3[i], var4[i], var5[i], var6[i])
    # print(op_params.mtip)
    lambda0, load = bemt_edgewise(rotor, op_params)
    lam0_vec = np.append(lam0_vec, lambda0)
    load_6dim[i] = load

# calculate NNBET reqiured time
t_bemt = time.time() - start_time_bemt
print('Time required for each round of BEMT (second): ', round(t_bemt/len(var_mat), 3))

#%% save the data
export_data(var_mat, lam0_vec, load_6dim)


