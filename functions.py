"""
Created on Wed Jan 24 2024

@author: Pedram H. Dabaghian
"""

import numpy as np
import os
import torch

#%% save generated data
def export_data(var_mat, lambda0, load):
    
    n_sample = np.shape(var_mat)[0]
    folder = 'nnbet8'
    if not os.path.exists('./Results/' + folder):
        os.makedirs('./Results/'+ folder)
    filename = './Results/'+ folder + '/Nsample_' + str(n_sample) + '.npz'
    np.savez(filename, var_mat=var_mat, lambda0=lambda0, load=load)



def import_data(n_row):

    folder = 'nnbet8'
    filename = './Results/'+ folder + '/Nsample_' + str(n_row) + '.npz'
    data = np.load(filename, allow_pickle=True)
    var_mat = data['var_mat']
    lambda0 = data['lambda0']
    load = data['load']
    
    return var_mat, lambda0, load

#%% manage PINN model
def save_model_pinn(model, n_sample):
   
    folder = 'PINN_models' 
    if not os.path.exists(folder):
        os.makedirs(folder)
    model_pt_file = folder + '/find_lambda0' + '_Nsample_' + str(n_sample) + '.pth' #.pt or .pth
    torch.save(model, model_pt_file)



def call_model_pinn(n_sample):
    
    folder = 'PINN_models' 
    if not os.path.exists(folder):
        os.makedirs(folder)
    model_pt_file = folder + '/find_lambda0' + '_Nsample_' + str(n_sample) + '.pth' #.pt or .pth
    model = torch.load(model_pt_file)
    return model





