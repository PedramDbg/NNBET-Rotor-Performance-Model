"""
Created on Wed Jan 24 2024

@author: Pedram H. Dabaghian
"""

# User_functions.py

import numpy as np

def airfoil_table(data_af, data_high_aoa):
    len1 = data_af.shape[0]
    len2 = data_high_aoa.shape[0]

    master_table = np.zeros((2 * len2 + len1, 4))

    for i in range(master_table.shape[0]):
        if i < len2:
            master_table[i, 0] = -data_high_aoa[len2 - i - 1, 0]
            master_table[i, 1] = -data_high_aoa[len2 - i - 1, 1]
            master_table[i, 2] = data_high_aoa[len2 - i - 1, 2]
        elif i < (len2 + len1):
            idx = i - len2
            master_table[i, 0] = data_af[idx, 0]
            master_table[i, 1] = data_af[idx, 1]
            master_table[i, 2] = data_af[idx, 2]
            master_table[i, 3] = data_af[idx, 4]
        else:
            idx = i - len2 - len1
            master_table[i, 0] = data_high_aoa[idx, 0]
            master_table[i, 1] = data_high_aoa[idx, 1]
            master_table[i, 2] = data_high_aoa[idx, 2]

    return master_table


def find_twist_linear(twist, root_cut, r):
    stwist = np.zeros_like(r)
    theta_tw = twist / (1 - root_cut)

    for i in range(len(r)):
        if r[i] >= root_cut:
            stwist[i] = theta_tw * (r[i] - 0.75)

    return stwist


def find_chord_linear(sigma, Nb, taper, root_cut, r):
    cbar_75 = sigma * np.pi / Nb
    cbar_tip = cbar_75 / (1 + 0.25 * (taper - 1) / (1 - root_cut))
    cbar_root = cbar_tip * taper

    c_bar = np.zeros_like(r)

    for i in range(len(r)):
        if r[i] >= root_cut:
            c_bar[i] = cbar_tip * (1 + (taper - 1) * (1 - r[i]) / (1 - root_cut))

    AR_exact = 2 * (1 - root_cut) / (cbar_root + cbar_tip)
    # print(f'AR_exact = {AR_exact}')

    return c_bar
