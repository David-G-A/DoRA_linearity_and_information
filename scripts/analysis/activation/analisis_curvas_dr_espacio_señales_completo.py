#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat May 23 17:23:12 2026

@author: david
"""


#%%

import sys
# My functions and plotting styles
FUNCTIONS_DIR = '/home/david/Documentos/Doctorado/Proyecto investigación/Proyecto/scripts'
sys.path.append(FUNCTIONS_DIR)
import functions.distributions as distr
import functions.information as info
import functions.stochastic as stoch
import functions.dose_response as dr
from plotting.style import PLOT_STYLES, FONT_SIZES

# Python libraries
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
import matplotlib.cm as cm
from collections import defaultdict


#%% DIRECTORIOS PARA IMPORTAR Y EXPORTAR


DATA_DIR_VAR_KX = '/home/david/Documentos/Doctorado/Proyecto investigación/Proyecto/data/activation_KY_scan/complete_signal_space'

EXPORT_DIR = "/home/david/Documentos/Doctorado/Proyecto investigación/Proyecto/figures"

#%% CARGAR ARCHIVOS DE DATOS

FOLDER = 'Kd_1e-7'

params = np.load(f'{DATA_DIR_VAR_KX}/{FOLDER}/params.npz')


dr_curves_data = np.load(
    f'{DATA_DIR_VAR_KX}/{FOLDER}/dose_response_curves.npz'
)

stoch_data = np.load(
    f'{DATA_DIR_VAR_KX}/{FOLDER}/stochastic.npz',
    allow_pickle=True,
)

#%% IMPORTAR VARIABLES

# Parámetros
VOL = params['VOL']
X_tot = params['X_tot']
Y_tot = params['X_tot']
num_signals = params['num_signals']
S_vals = params['S_vals']
K_X = dr_curves_data['K_d']
K_Y_vals = dr_curves_data['K_Y_vals']

signal_space = stoch_data['signal_space']
P_Ya_given_S = stoch_data['P_Ya_given_S']

#%%

Xss = X_tot * (S_vals / (K_X + S_vals))

Yss = Y_tot * (Xss / (K_Y_vals[35] + Xss))

plt.plot(S_vals, Xss)
plt.plot(S_vals, Yss)
plt.show()

plt.semilogx(S_vals, Xss)
plt.semilogx(S_vals, Yss)
plt.show()

#%%

means_per_KY = []

for distributions_per_parameter in P_Ya_given_S:

    means = []

    for distribution in distributions_per_parameter:
        
        mean = sum(state * prob for state, prob in distribution.items())
        means.append(mean)
        
    means_per_KY.append(means)

#%%

KY = 35

Yss = Y_tot * (Xss / (K_Y_vals[KY] + Xss))

Yss_particles = stoch.convert_to_particles(Yss, VOL)

plt.plot(S_vals, Yss_particles)
plt.scatter(signal_space, means_per_KY[KY])
plt.show()

#%%

plt.plot(S_vals[:20], Yss_particles[:20])
plt.scatter(signal_space[:20], means_per_KY[KY][:20])
plt.show()

