"""
Created on Wed Jan 24 2024

@author: Pedram H. Dabaghian
"""

import numpy as np
import matplotlib.pyplot as plt
from set_global import *
from inputs import define_rotor, define_op_params
from AMP import bemt_edgewise, nnbet_v8
import torch
import pandas as pd
from pinn_model import Lambda0Predictor
import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

# Define NN-BET model
nnbet = Lambda0Predictor()
# Load the state dictionary
state_dict = torch.load(r".\PINN_models\nnbet_v8.pth", weights_only=True)
nnbet.load_state_dict(state_dict)

#%% 
# Define rotation
rpm = 12000
omega = rpm* np.pi/30
rot_flag = 1

n_points = 111
vc_vec = np.linspace(-5, 5, n_points)
load_edgewise_bemt = np.zeros( (6, len(vc_vec)) )
load_bemt = np.zeros( (6, len(vc_vec)) )
load_edgewise_nnbet = np.zeros( (6, len(vc_vec)) )
load_nnbet = np.zeros( (6, len(vc_vec)) )
lambda0_vec = []

# Rotor configuration
theta0_deg = 8
thetac_deg = 0
thetas_deg = 0
twist = -5
taper = 3
solidity = 0.07
root_cut = 0.15
Nb = 2

airfoil = np.loadtxt("./data_airfoil/naca4412_500k_full.dat")
# Define rotor
rotor = define_rotor(twist, taper, solidity/Nb, root_cut, Nb, airfoil)
A = np.pi* rotor.R**2
vtip = rotor.R* omega
muz_vec = []

for i in range(len(vc_vec)):
    print(i)
    # Define axial flight
    vz = -vc_vec[i]
    muz = vz/ (rotor.R* omega)
    muz_vec.append(muz)
    # print('muz =', muz)
    
    # 11 features (rotor configurations & operating parameters)
    X_arr =        np.array([0, 0, muz,\
                             theta0_deg,  thetac_deg,   thetac_deg, \
                                 twist,   taper,   solidity/Nb,  root_cut,    Nb]) 
        
    X_arr_scaled = np.array([ 0, 0, muz, \
                  (theta0_deg - 5)/(20 - 5), (thetac_deg + 5)/10, (thetas_deg + 5)/10, \
                      (twist + 30)/30, 1/taper, 10*solidity/Nb, root_cut, Nb/10 ])
    
    # Define operating conditions and dimensionalization
    op_params = define_op_params(X_arr[0], X_arr[1], X_arr[2], X_arr[3], X_arr[4], X_arr[5]) 
    f_dim = rotor.Nb* rho* A* vtip**2
    m_dim = rotor.Nb* rho* A* vtip**2* rotor.R
    
    # BEMT
    _, load_edgewise_bemt[:, i] = bemt_edgewise(rotor, op_params)
    load_bemt[0:3, i] = load_edgewise_bemt[0:3, i]* f_dim
    load_bemt[3:6, i] = load_edgewise_bemt[3:6, i]* m_dim
    
    # NN-BET
    X = torch.tensor(X_arr_scaled, dtype=torch.float32)
    
    with torch.no_grad():
        lambda0 = nnbet(X) # predicted lambda0s
        lambda0_vec.append(np.array(lambda0))
    _, load_edgewise_nnbet[:, i] = nnbet_v8(rotor, op_params, lambda0)
    load_nnbet[0:3, i] = load_edgewise_nnbet[0:3, i]* f_dim
    load_nnbet[3:6, i] = load_edgewise_nnbet[3:6, i]* m_dim

print("Range of muz_vec = ", np.min(muz_vec), 'to', np.max(muz_vec))
error_mat = np.zeros_like(load_bemt)
threshold = 1e-30
load_bemt[abs(load_bemt) < threshold] = 0
load_nnbet[abs(load_nnbet) < threshold] = 0
# Error evaluation
non_zero_mask = load_bemt != 0
error_mat[non_zero_mask] = 100 * (load_bemt[non_zero_mask] - load_nnbet[non_zero_mask]) / load_bemt[non_zero_mask]


#%%
import matplotlib as mpl

# --- GLOBAL SETTINGS ---
# 1. Global line width
mpl.rcParams['lines.linewidth'] = 6

# 2. Global label font sizes
mpl.rcParams['axes.labelsize'] = 40
mpl.rcParams['xtick.labelsize'] = 30
mpl.rcParams['ytick.labelsize'] = 30

# 3. Global tick size (length and width)
mpl.rcParams['xtick.major.size'] = 8
mpl.rcParams['ytick.major.size'] = 8
mpl.rcParams['xtick.major.width'] = 2
mpl.rcParams['ytick.major.width'] = 2

# 4. Grid
mpl.rcParams['axes.grid'] = True
mpl.rcParams['grid.linewidth'] = 0.7

# 5. Global control on grid and its width
mpl.rcParams['axes.grid'] = True
mpl.rcParams['grid.linewidth'] = 0.7

# --- PLOT CREATION ---
fig, axs = plt.subplots(2, 3, figsize=(34, 14))

# Custom ticks
xticks = np.arange(-6, 6, 2)  # Same x-ticks for all
yticks_list = [
    [-6e-17, 0, 6e-17],  # Fx
    [0, 3e-17, 6e-17],    # Fy
    [-3, -5, -7],    # Fz
    [-6e-17 , 0, 6e-17],  # Mx
    [ -4e-17, 0, 4e-17],      # My
    [2e-2, 3e-2, 4e-2],      # Mz
]

axs[0,0].plot(vc_vec, load_bemt[0, :], label='BEMT', color='green', linestyle='--')  # Dashed line for BEMT
axs[0,0].plot(vc_vec, load_nnbet[0, :], label='NN-BET', color='red')
axs[0,0].set_ylabel(r'$F_x (N)$')
axs[0,0].set_yticks(yticks_list[0])

axs[0,1].plot(vc_vec, load_bemt[1, :], label='BEMT', color='green', linestyle='--')  # Dashed line for BEMT
axs[0,1].plot(vc_vec, load_nnbet[1, :], label='NN-BET', color='red')
axs[0,1].set_ylabel(r'$Fy (N)$')
axs[0,1].set_yticks(yticks_list[1])

axs[0,2].plot(vc_vec, load_bemt[2, :], label='BEMT', color='green', linestyle='--')  # Dashed line for BEMT
axs[0,2].plot(vc_vec, load_nnbet[2, :], label='NN-BET', color='red')
axs[0,2].set_ylabel(r'$Fz (N)$')
axs[0,2].set_yticks(yticks_list[2])

axs[1,0].plot(vc_vec, load_bemt[3, :], label='BEMT', color='green', linestyle='--')  # Dashed line for BEMT
axs[1,0].plot(vc_vec, load_nnbet[3, :], label='NN-BET', color='red')
axs[1,0].set_xlabel(r'$V_c (m/s)$')
axs[1,0].set_ylabel(r'$Mx (N)$')
axs[1,0].set_yticks(yticks_list[3])

axs[1,1].plot(vc_vec, load_bemt[4, :], label='BEMT', color='green', linestyle='--')  # Dashed line for BEMT
axs[1,1].plot(vc_vec, load_nnbet[4, :], label='NN-BET', color='red')
axs[1,1].set_xlabel(r'$V_c (m/s)$')
axs[1,1].set_ylabel(r'$My (N)$')
axs[1,1].set_yticks(yticks_list[4])

axs[1,2].plot(vc_vec, load_bemt[5, :], label='BEMT', color='green', linestyle='--')  # Dashed line for BEMT
axs[1,2].plot(vc_vec, load_nnbet[5, :], label='NN-BET', color='red')
axs[1,2].set_xlabel(r'$V_c (m/s)$')
axs[1,2].set_ylabel(r'$Mz (N)$')
axs[1,2].set_yticks(yticks_list[5])

# ✅ Force scientific notation
from matplotlib.ticker import ScalarFormatter
axs[1,2].yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
axs[1,2].ticklabel_format(style='sci', axis='y', scilimits=(-2, 2))

for ax in axs.flat:
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.2)       # Adjust border thickness
        spine.set_edgecolor('black')   # Change color if needed
        
plt.subplots_adjust(
    left=0.07,    # space on the left of the figure
    right=0.97,   # space on the right
    top=0.95,     # space on the top
    bottom=0.15,  # space on the bottom (leave more if legend is below)
    wspace=0.25,  # space between columns
    hspace=0.3    # space between rows
)

handles, labels = axs[0,0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=2, fontsize=35)
plt.subplots_adjust(bottom=0.2)
        
fig.align_ylabels()
plt.show()

fig.savefig("../figures/results/axial.png", dpi=500, bbox_inches='tight')


#%%
fig, axs = plt.subplots(2, 1, figsize=(12, 14))

# Custom ticks
xticks = np.arange(-6, 6, 2)  # Same x-ticks for all
yticks_list = [
    [-3, -5, -7],    # Fz
    [2e-2, 3e-2, 4e-2]      # Mz
]

axs[0].plot(vc_vec, load_bemt[2, :], label='BEMT', color='green', linestyle='--')  # Dashed line for BEMT
axs[0].plot(vc_vec, load_nnbet[2, :], label='NN-BET', color='red')
axs[0].set_ylabel(r'$Fz (N)$')
axs[0].set_yticks(yticks_list[0])

axs[1].plot(vc_vec, load_bemt[5, :], label='BEMT', color='green', linestyle='--')  # Dashed line for BEMT
axs[1].plot(vc_vec, load_nnbet[5, :], label='NN-BET', color='red')
axs[1].set_xlabel(r'$V_c (m/s)$')
axs[1].set_ylabel(r'$Mz (N)$')
axs[1].set_yticks(yticks_list[1])

# ✅ Force scientific notation
from matplotlib.ticker import ScalarFormatter
axs[1].yaxis.set_major_formatter(ScalarFormatter(useMathText=True))
axs[1].ticklabel_format(style='sci', axis='y', scilimits=(-2, 2))

for ax in axs.flat:
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(1.2)       # Adjust border thickness
        spine.set_edgecolor('black')   # Change color if needed
        
plt.subplots_adjust(
    left=0.07,    # space on the left of the figure
    right=0.97,   # space on the right
    top=0.95,     # space on the top
    bottom=0.15,  # space on the bottom (leave more if legend is below)
    wspace=0.25,  # space between columns
    hspace=0.3    # space between rows
)

handles, labels = axs[0,0].get_legend_handles_labels()
fig.legend(handles, labels, loc='lower center', ncol=2, fontsize=35)
plt.subplots_adjust(bottom=0.2)
        
fig.align_ylabels()
plt.show()

fig.savefig("../figures/results/axial-2.png", dpi=500, bbox_inches='tight')
