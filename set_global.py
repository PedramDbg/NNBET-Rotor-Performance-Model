"""
Created on Wed Jan 24 2024

@author: Pedram H. Dabaghian
"""

import math

# [https://www.omnicalculator.com/physics/speed-of-sound]
sound_speed = 340.2      # speed of sound in air at 15 Celsius in m/s
# [https://www.engineeringtoolbox.com/air-density-specific-weight-d_600.html]
rho = 1.2256             # density of the air at 15 Celsius in kg/m3 
# [https://www.engineeringtoolbox.com/air-absolute-kinematic-viscosity-d_601.html]
dyn_visc = 17.89e-6      # dynamic viscosity of the air at 15 Celsius in N.s/m2 or Pa.s

ft_to_m = 0.3048
inch_to_m = 0.0254
lbs_to_N = 4.44822
hp_to_Watts = 745.7
knots_to_mps = 0.514444