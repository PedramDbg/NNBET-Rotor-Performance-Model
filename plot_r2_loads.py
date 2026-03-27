"""
Created on Wed Jan 24 12:51:13 2024

@author: Pedram H. Dabaghian
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

n = 54000

folder_pinn = 'data_pinn'
filename_pinn = './Results/'+ folder_pinn + '/data1-Nsample_' + str(n) + '.npz'
data_pinn = np.load(filename_pinn)

R2_pinn_train = data_pinn['R2_pinn_train']
R2_pinn_test = data_pinn['R2_pinn_test']
print(list(data_pinn.keys()))
print('R2 value for lambda0 (mean inflow) in the test set = ', data_pinn['R2_lambda0_test'])

#%% Plot R2 values for both test and training sets
labels = [['$F_x$', '$F_y$', '$F_z$'], ['$M_x$', '$M_y$', '$M_z$']]
flat_labels = [item for sublist in labels for item in sublist]  # Flatten the nested list

# X-axis positions for the bars
x = np.arange(len(R2_pinn_train))

# Bar width
bar_width = 0.2

# Create the bar chart
fig, ax = plt.subplots(figsize=(12, 6))
bars1 = ax.bar(x + bar_width/2, R2_pinn_train, bar_width, color='#FF9888', label='NNBET(Train)')
bars2 = ax.bar(x + 3*bar_width/2, R2_pinn_test, bar_width, color='#FF3333', label='NNBET(Test)')

# Add the labels, title, and legend
ax.set_xlabel('Forces and Moments', fontsize=18)
ax.set_ylabel('$R^2$ Values', fontsize=18)
ax.set_title('$R^2$ for Training & Test Set', fontsize=20)
ax.set_xticks(x)
ax.set_xticklabels(flat_labels, ha="center")

# Position the legend in the bottom right corner
ax.legend(loc='lower right')

# Add the value of each bar on top of it
# for bars in [bars1, bars2, bars3, bars4]:
for bars in [bars1, bars2]:
    for bar in bars:
        yval = bar.get_height()  # Get the height of the bar (the value)
        ax.text(
            bar.get_x() + bar.get_width()/2,  # X position of the text
            1.01*yval,  # Y position of the text
            f'{yval:.2f}',  # The text to display (formatted to 2 decimals)
            ha='center', va='bottom',  # Horizontal and vertical alignment
            fontsize=8,  # Font size
            color='black'  # Font color
        )

# Show the plot
plt.tight_layout()
plt.show()

#%% Plot R2 values for test set
labels = [['$F_x$', '$F_y$', '$F_z$'], ['$M_x$', '$M_y$', '$M_z$']]
flat_labels = [item for sublist in labels for item in sublist]  # Flatten the nested list

# X-axis positions for the bars
x = np.arange(len(R2_pinn_train))

# Bar width
bar_width = 0.3

# Create the bar chart
fig, ax = plt.subplots(figsize=(12, 6))
bars01 = ax.bar(x + bar_width/2, R2_pinn_test, bar_width, color='#FF3333', label='NNBET(Test)')

# Add the labels, title, and legend
ax.set_xlabel('Forces and Moments', fontsize=18)
ax.set_ylabel('$R^2$ Values', fontsize=18)
ax.set_title('$R^2$ for Test Set', fontsize=20)
# ax.set_title('$R^2$ for Test Set', fontsize=20)
ax.set_xticks(x)
ax.set_xticklabels(flat_labels, ha="center")

# Position the legend in the bottom right corner
ax.legend(loc='lower right')

# Add the value of each bar on top of it
# for bars in [bars01, bars02]:
for bars in [bars01]:
    for bar in bars:
        yval = bar.get_height()  # Get the height of the bar (the value)
        ax.text(
            bar.get_x() + bar.get_width()/2,  # X position of the text
            1.0*yval,  # Y position of the text
            f'{yval:.2f}',  # The text to display (formatted to 2 decimals)
            ha='center', va='bottom',  # Horizontal and vertical alignment
            fontsize=15,  # Font size
            color='black'  # Font color
        )

# Show the plot
plt.tight_layout()
plt.show()


#%% Plot forces and moments obtained by the models
import matplotlib.gridspec as gridspec

load_bemt = data_pinn['load_bemt_test']
load_pinn = data_pinn['load_pinn_test']

plt.figure(figsize=(18, 24))
[nrow, ncol] = [3, 2]
gs = gridspec.GridSpec(nrow, ncol)
gs.update(hspace=0.4)
col = 0
for i in range(ncol):
    k = 0
    for j in range(nrow):
        ax = plt.subplot(gs[j,i])
        # ax.spines['top'].set_visible(False)
        # ax.spines['right'].set_visible(False)
        # plt.tick_params(which='both', top='off', right='off')
    
        ax.set_title(str(labels[i][k]), fontsize='24')
        [min_val, max_val] = [np.min(load_bemt[:,col]), np.max(load_bemt[:,col])]
        line = np.linspace(min_val, max_val, 100)
        ax.plot(line, line, color='k', linestyle='-.')
        ax.scatter(load_bemt[:,col], load_pinn[:,col], s=100, facecolors='none', edgecolors='#FF3333', alpha=0.6)
        k+=1
        col+=1
# Add text annotation
plt.text(-0.008, 0.001, 'NNBET', fontsize=24, color='black', ha='center', rotation=90)
plt.text(-0.008, 0.0085, 'NNBET', fontsize=24, color='black', ha='center', rotation=90)
plt.text(-0.008, 0.0155, 'NNBET', fontsize=24, color='black', ha='center', rotation=90)
plt.text(-0.005, -0.002, 'BEMT', fontsize=24, color='black', ha='center')
plt.text(0.0015, -0.002, 'BEMT', fontsize=24, color='black', ha='center')




