"""
Created on Wed Jan 24 2024

@author: Pedram H. Dabaghian


This file contains any input required for data_gen, nnbet_training
Re = 500k

Features and their range are as follows:
    1.  mu_x         -0.4      0.4
    2.  mu_y         -0.4      0.4
    3.  mu_z         -0.04     0.04
    4.  theta_0       5        20     deg
    5.  theta_c      -5        5      deg
    6.  theta_s      -5        5      deg
    7.  twist        -30       0      deg
    8.  taper         1        5
    9.  sigma/Nb      0.01     0.1
    10. root_cut/R    0.1      0.4
    11. Nb            1        10     (integer)
    
"""

import numpy as np

rpm = 10000 # Ma_tip=0.4, R=0.1m, sound_speed=340.2m/s
rot_flag = 1

n_randsample = 49000 # number of random samples
n_subsample = 1000# number of non-random samples for each feature

#%% create features
var_min   = np.array([ -.4,   -.4,  -.04,    5,  -5,  -5,  -30,   1,   .01,    .1,    1 ])
var_max   = np.array([  .4,    .4,   .04,   20,   5,   5,    0,   5,    .1,    .4,   10 ])
var_base  = np.array([   0,     0,     0,   10,   0,   0,    0,   1,  .025,    .1,    4 ])

base_mat = np.tile(var_base.reshape(-1,1), len(var_base)* n_subsample).T
feature_mat = np.zeros( (n_randsample, len(var_base)) )

for i in range(len(var_base)-1):
    np.random.seed(100*i+20) 
    # Make different random cases
    feature_mat[:, i] = np.random.uniform(0, 1, n_randsample)* (var_max[i] - var_min[i]) + var_min[i]
    # Create non-random cases
    base_mat[n_subsample*i : n_subsample*(i+1), i] = np.linspace(var_min[i], var_max[i], n_subsample)
    
#%%
# Add Nb to the features (Nb is a discrete parameter ranging from 1 to 10)  
feature_mat[:, -1] = [np.random.randint(var_min[-1], var_max[-1]+1) for i in range(n_randsample)]
base_mat[n_subsample*(len(var_base)-1):, -1] = [np.random.randint(var_min[-1], var_max[-1]+1) for i in range(n_subsample)]

#%%
# Create input matrix by stacking feature and base matrix together for all airfoils
var_mat = np.concatenate((base_mat, feature_mat), axis=0)

#%%
#The model expects rows of data with "n_feature" variables (the first argument at the first layer set to "n_feature")
#The first hidden layer has "n_lay[0]" neurons, followed by a ReLU activation function
#The second hidden layer has "n_lay[1]" neurons, followed by another ReLU activation function and so on ...
#The output layer has "np.shape(Y)[1]" neurons, which is the sixe of the output, followed by a sigmoid activation function
lay1 = 1000
lay2 = 1000
lay0 = len(var_base)
nlay_pinn = [ lay0, lay1, lay2, lay0, 1 ]
nlay_dnn  = [ lay0, lay1, lay2, lay0, 6 ]

n_epochs = 300
batch_size = 50
lr = 0.001


