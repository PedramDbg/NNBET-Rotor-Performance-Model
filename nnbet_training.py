"""
Created on Wed Jan 24 2024

@author: Pedram H. Dabaghian
"""

# libraries
from set_global import *
from inputs import define_rotor, define_op_params
from AMP import bemt_edgewise, nnbet_v8
from functions import import_data, save_model_pinn, call_model_pinn
from ann_inp import *
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import os
import time
import copy

# Set random seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

#%% 
'''TRAIN PHASE
Neural Network Blade Element Theory (NN-BET [v8]) approach is created in this code to predict 
load using features.
Features are as follows:
    1. Rotor configurations
    2. Operating parameters
Here, first, NN is employed to estimate mean inflow (lambda0 ), then BET finds loads in all spatiotemporal elements'''

var_mat, lambda0_vec, load_vec = import_data(len(var_mat))
var1  = var_mat[:, 0]         # mu_x
var2  = var_mat[:, 1]         # mu_y
var3  = var_mat[:, 2]         # mu_z
var4  = var_mat[:, 3]         # theta_0 
var5  = var_mat[:, 4]         # theta_c 
var6  = var_mat[:, 5]         # theta_s 
var7  = var_mat[:, 6]         # twist 
var8  = var_mat[:, 7]         # taper 
var9  = var_mat[:, 8]         # sigma/Nb
var10 = var_mat[:, 9]         # root-cut/R
var11 = var_mat[:, 10]        # Nb

def scale_to_0_1(vector):
    min_val = np.min(vector)
    max_val = np.max(vector)
    vector_scaled = (vector - min_val) / (max_val - min_val)
    return vector_scaled

# Scale the input data
var4_scaled  = scale_to_0_1(var_mat[:, 3])         # theta_0 (scale 0-1)
var5_scaled  = scale_to_0_1(var_mat[:, 4])         # theta_c (scale 0-1)
var6_scaled  = scale_to_0_1(var_mat[:, 5])         # theta_s (scale 0-1)
var7_scaled  = scale_to_0_1(var_mat[:, 6])         # twist (scale 0-1)
var8_scaled  = 1/ var_mat[:, 7]                    # 1/taper 
var9_scaled  = 10* var_mat[:, 8]                   # 10*sigma/Nb
var11_scaled = var_mat[:, 10]/ 10                  # Nb/10

# Stack the arrays column-wise to form a matrix
var_mat_scaled = np.column_stack((var1, var2, var3, var4_scaled, var5_scaled, var6_scaled,\
                                  var7_scaled, var8_scaled, var9_scaled, var10, var11_scaled))

#%%
# Total number of samples
num_samples = var_mat.shape[0]

# Generate random indices
indices = np.arange(num_samples)
np.random.shuffle(indices)

# Split indices
split_index = int(num_samples * 0.9)  # 90% for training
train_indices = indices[:split_index]
test_indices = indices[split_index:]

# Split the data
x_train, x_test = var_mat_scaled[train_indices, :], var_mat_scaled[test_indices, :]
y_train, y_test = lambda0_vec[train_indices], lambda0_vec[test_indices]
load_train, load_test = load_vec[train_indices, :], load_vec[test_indices, :]

# X and Y should be converted to PyTorch tensors first.
X_test = torch.tensor(x_test, dtype=torch.float32)
Y_test = torch.tensor(y_test, dtype=torch.float32).reshape(-1, 1)
X = torch.tensor(x_train, dtype=torch.float32)
Y = torch.tensor(y_train, dtype=torch.float32).reshape(-1, 1)

#%%
class Lambda0Predictor(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden1 = nn.Linear(nlay_pinn[0], nlay_pinn[1])
        self.act1 = nn.ReLU()
        self.hidden2 = nn.Linear(nlay_pinn[1], nlay_pinn[2])
        self.act2 = nn.ReLU()
        self.hidden3 = nn.Linear(nlay_pinn[2], nlay_pinn[3])
        self.act3 = nn.ReLU()
        self.output = nn.Linear(nlay_pinn[3], nlay_pinn[-1])
  
    def forward(self, x):
        x = self.act1(self.hidden1(x))
        x = self.act2(self.hidden2(x))
        x = self.act3(self.hidden3(x))
        x = self.output(x) 
        return x

#%% Training 
def train_model(model, X, Y, loss_fn, optimizer, n_epochs, batch_size):
    # loss_vec = []
    for epoch in range(n_epochs):
        for i in range(0, len(X), batch_size):
            Xbatch = X[i:i+batch_size]
            Y_pred = model(Xbatch)
            Ybatch = Y[i:i+batch_size]
            loss = loss_fn(Y_pred, Ybatch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        print(f'Finished epoch {epoch}, latest loss {loss}')

# This boolean variable should be changed before testing ------------------------
TRAIN_MODEL = False  # Set to True for train & set to False for testing

model_pinn = Lambda0Predictor()

# Define loss function and optimizer
loss_fn = nn.MSELoss()

optimizer = optim.Adam(model_pinn.parameters(), lr) # lr is defined in input

# Train the model only if needed
if TRAIN_MODEL:
    train_model(model_pinn, X, Y, loss_fn, optimizer, n_epochs, batch_size)
    
    #save model
    # save_model_pinn(model_pinn, len(X))
    torch.save(model_pinn.state_dict(), r".\PINN_models\nnbet_v8.pth")

#%%
#Import NN-BET
model = Lambda0Predictor()
# Load the state dictionary
state_dict = torch.load(r".\PINN_models\nnbet_v8.pth", weights_only=True)
model.load_state_dict(state_dict)


# Evaluate lambda0 predictions which are derived directly from NN model
with torch.no_grad():
    lambda0_pred_train = model(X) # predicted lambda0s

lambda0_pred_train = lambda0_pred_train.numpy().flatten()

rss_lambda0_train = np.sum(np.square(y_train - lambda0_pred_train))
tss_lambda0_train = np.sum(np.square(y_train - np.mean(y_train)))
R2_lambda0_train = 1-(rss_lambda0_train/tss_lambda0_train)
print('R2_lambda0_train = ', R2_lambda0_train)

#%% Evaluate training set
airfoil = np.loadtxt("./data_airfoil/naca4412_500k_full.dat")
load_pinn_train = []
start_time_pinn = time.time()
for i, j in enumerate(train_indices):
    print('i_nnbet_train =', i)
    rotor = define_rotor(var7[j], var8[j], var9[j], var10[j], var11[j], airfoil)
    op_params = define_op_params(var1[j], var2[j], var3[j], var4[j], var5[j], var6[j])
    _, load = nnbet_v8(rotor, op_params, lambda0_pred_train[i])
    load_pinn_train.append(load)    

# Calculate NNBET reqiured time
t_pinn = time.time() - start_time_pinn
print('Time required for each round of NNBET (second): ', round(t_pinn/len(X), 3))

load_pinn_train = np.array([load_pinn_train[i] for i in range(len(load_pinn_train))])
load_bemt_train = load_vec[train_indices]
load_pinn_train_original = load_pinn_train

#%%
# Filter the erroneous element of load -----------------------------
filtering = 0
if filtering == 1:
    filtered_indices = np.array([     ]) # fill the braket with row numbers of erroneous samples
    load_pinn_train[filtered_indices, :] = load_bemt_train[filtered_indices, :] 
# --------------------------------------------------------------------------------------

error = load_bemt_train - load_pinn_train
row, col = np.unravel_index(np.argmax(error), error.shape)
print(f"Max error at row {row}, column {col}")
print("BEMT load:", load_bemt_train[row, col])
print("PINN load:", load_pinn_train[row, col])

# evaluation
rss_pinn_train = np.sum(np.square(load_bemt_train - load_pinn_train), 0)
tss_pinn_train = np.sum(np.square(load_bemt_train - np.mean(load_bemt_train, axis=0)), 0)
R2_pinn_train = 1-(rss_pinn_train/tss_pinn_train)
print('R2_pinn_train = ', R2_pinn_train)
print('R2_lambda0_train = ', R2_lambda0_train)

#%%'''
'''TEST PHASE 
---------------------------------------------------------------------------------'''
# Call PINN model
model_pinn_test = call_model_pinn(len(X))

with torch.no_grad():
    lambda0_pred_test = model_pinn_test(X_test) # predicted lambda0s

load_pinn_test = []
load_ex_vec = []
lambda0_ex_vec = []
for i, j in enumerate(test_indices):
    print('i_nnbet_test = ', i)
    rotor = define_rotor(var7[j], var8[j], var9[j], var10[j], var11[j], airfoil)
    op_params = define_op_params(var1[j], var2[j], var3[j], var4[j], var5[j], var6[j])
    _, load = nnbet_v8(rotor, op_params, lambda0_pred_test[i])
    load_pinn_test.append(load)  
    
    # lam, load_ex = bemt_edgewise(rotor, op_params)
    # load_ex_vec.append(load_ex)
    # lambda0_ex_vec.append(lam)

load_pinn_test = np.array([load_pinn_test[i] for i in range(len(load_pinn_test))])
# load_ex_vec = np.array([load_ex_vec[i] for i in range(len(load_ex_vec))])
load_bemt_test = load_vec[test_indices]  
  
# lambda0_ex_vec = np.array([lambda0_ex_vec[i] for i in range(len(lambda0_ex_vec))])
lambda0_pred_test = lambda0_pred_test.numpy().flatten()

#%% Evaluation
# Evaluate lambda0 predictions which are derived directly from PINN model
rss_lambda0_test = np.sum(np.square(y_test - lambda0_pred_test))
tss_lambda0_test = np.sum(np.square(y_test - np.mean(y_test)))
R2_lambda0_test = 1-(rss_lambda0_test/tss_lambda0_test)
print('R2_lambda0_test = ', R2_lambda0_test)

# evaluate load predictions which are derived by feeding the Blade Element Theory (BET) process by lambda0s found by PINN model
rss_pinn_test = np.sum(np.square(load_bemt_test - load_pinn_test), 0)
tss_pinn_test = np.sum(np.square(load_bemt_test - np.mean(load_bemt_test, axis=0)), 0)
R2_pinn_test = 1-(rss_pinn_test/tss_pinn_test)
print('R2_pinn_test = ', R2_pinn_test)

#%%
# error = load_bemt_test - load_pinn_test
# row, col = np.unravel_index(np.argmax(error), error.shape)
# print(f"Max error at row {row}, column {col}")
# print("BEMT load:", load_bemt_test[row, col])
# print("PINN load:", load_pinn_test[row, col])

#%%
# error_load_test = 100* (load_bemt_test - load_pinn_test)/ (load_bemt_test + 1e-20)

# # Create a boxplot
# plt.figure(figsize=(10, 6))
# plt.boxplot(error_load_test, vert=True, patch_artist=True, notch=True, labels=[f"Column {i+1}" for i in range(error_load_test.shape[1])])

# # Add labels and title
# plt.title("Column-wise Statistics of error_load_test", fontsize=16)
# plt.xlabel("Columns", fontsize=14)
# plt.ylabel("Values", fontsize=14)
# plt.grid(axis='y', linestyle='--', linewidth=0.5)
# plt.show()

#%% save the data
save_data = 0
if save_data == 1:
    folder = 'data_pinn'
    if not os.path.exists('./Results/' + folder):
        os.makedirs('./Results/'+ folder)
    filename = './Results/'+ folder + '/data1-Nsample_' + str(len(X)) + '.npz'
    np.savez(filename, lambda0_vec=lambda0_vec, load_vec=load_vec, X=X, Y=Y, X_test=X_test, Y_test=Y_test, \
              Xtrain=x_train, Ytrain=y_train, Xtest=x_test, Ytest=y_test,\
              lambda0_pred_train=lambda0_pred_train, lambda0_pred_test=lambda0_pred_test, \
                  load_bemt_train=load_bemt_train, load_pinn_train=load_pinn_train, \
                  load_bemt_test=load_bemt_test, load_pinn_test=load_pinn_test, \
                      R2_lambda0_train=R2_lambda0_train, R2_lambda0_test=R2_lambda0_test, \
                          R2_pinn_train=R2_pinn_train, R2_pinn_test=R2_pinn_test, \
                              n_epochs=n_epochs, batch_size=batch_size, lr=lr)

#'''