#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon May 25 18:38:36 2026

@author: david
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri May 22 18:46:30 2026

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


#DATA_DIR_VAR_KX = '/home/david/Documentos/Doctorado/Proyecto investigación/Proyecto/data/activation_KY_scan/vary_Kd'
DATA_DIR_VAR_KX = '/home/david/Documentos/Doctorado/Proyecto investigación/Proyecto/data/activation_KY_scan/complete_signal_space'

EXPORT_DIR = "/home/david/Documentos/Doctorado/Proyecto investigación/Proyecto/figures"

#%% CARGAR ARCHIVOS DE DATOS

#folders = ['Kd_1e-6', 'Kd_1e-7', 'Kd_1e-8']
folders = ['Kd_1e-7']

params_list = [
    np.load(f"{DATA_DIR_VAR_KX}/{folder}/params.npz")
    for folder in folders
]

dr_curves_data_list = [
    np.load(f'{DATA_DIR_VAR_KX}/{folder}/dose_response_curves.npz')
    for folder in folders
]

stoch_data_list = [
    np.load(f'{DATA_DIR_VAR_KX}/{folder}/stochastic.npz',
            allow_pickle=True)
    for folder in folders
]

#%% IMPORTAR VARIABLES

# Parámetros
VOL = params_list[0]['VOL']
X_tot = params_list[0]['X_tot']
Y_tot = params_list[0]['Y_tot']
num_signals = params_list[0]['num_signals']
S_vals = params_list[0]['S_vals']
K_Y_vals = params_list[0]['K_Y_vals']

# Curvas dosis-respuesta
K_X_list = [
    curve['K_d'] for curve in dr_curves_data_list
]
# K_Y_vals_list = [
#     curve['K_Y_vals'] for curve in dr_curves_data_list
# ]
Xa_curve_norm_list = [
    curve['Xa_curve_norm'] for curve in dr_curves_data_list
]
Ya_curves_norm_max_list = [
    curve['Ya_curves_norm_max'] for curve in dr_curves_data_list
]
Ya_curves_norm_tot_list = [
    curve['Ya_curves_norm_tot'] for curve in dr_curves_data_list
]

# Estocástico
signal_space_list = [
    stoch['signal_space'] for stoch in stoch_data_list
]
P_Ya_given_S_list = [
    stoch['P_Ya_given_S'] for stoch in stoch_data_list
]

#%% DEFINIMOS EJE PARA GRAFAR

KY_div_XT_vals = K_Y_vals/X_tot

#%% DORA NORM TOT Y MAX


# Medidas de DoRA normalizadas por tot
DoRA_vals_norm_tot_list = [
    dr.DoRA_metric(i, j)
    for i, j in zip(Ya_curves_norm_tot_list, Xa_curve_norm_list)
]

# Medidas de DoRA normalizadas por max
DoRA_vals_norm_max_list = [
    dr.DoRA_metric(i, j)
    for i, j in zip(Ya_curves_norm_max_list, Xa_curve_norm_list)
]

#%% CALCULAR INFORMACIÓN MUTUA PARA CADA K_Y

# Convertir espacio de señales [S10,S90] a partículas
signal_space_particles_list = [
    stoch.convert_to_particles(space, VOL)
    for space in signal_space_list
]


mutual_info_vals_list = []

for ssp, P_Ya_given_S in zip(signal_space_particles_list, P_Ya_given_S_list):

    mutual_info_vals = []

    # Definimos P(S)
    P_S = {s: 1 / num_signals for s in ssp}

    for k, _ in enumerate(K_Y_vals):

        # Calculamos P(S,R) a partir de P(S) y P(R|S)
        P_SR = info.joint_probability(P_S, P_Ya_given_S[k])

        # Calculamos P(R) a partir de P(S,R)
        P_R = info.marginalize_response(P_SR)

        mutual_info_vals.append(info.mutual_information(P_S, P_R, P_SR))

    mutual_info_vals_list.append(mutual_info_vals)

#%% CALCULAR RANGO DE RESPUESTA Y RUIDO

resp_range_list = []
noise_list = []

for P_Ya_given_S in P_Ya_given_S_list:
    resp_range = distr.response_range_from_distributions(P_Ya_given_S)
    noise = distr.average_fano_from_distributions(P_Ya_given_S)
    resp_range_list.append(resp_range)
    noise_list.append(noise)

#%%

def format_sci(x):
    return f"{x:.0e}".replace("e-0", "e-").replace("e+0", "e+")

#%% DEFINIR TAMAÑOS DE PLOTS

# Tamaño de las figuras
FIGSIZE_INDIV = (8, 6)
FIGSIZE_PANEL = (12, 4)

#%% GRAFICAR DoRA VS INFORMACIÓN (PLOTS PANEL)

plt.semilogx(
    KY_div_XT_vals,
    DoRA_vals_norm_tot_list[0],
    **PLOT_STYLES['dora_tot'],
    label='DoRA (Norm. $Y_T$)'
)

plt.semilogx(
    KY_div_XT_vals,
    DoRA_vals_norm_max_list[0],
    **PLOT_STYLES['dora_max'],
    label='DoRA (Norm. $Y^*_{\mathrm{SS}_\max}$)'
)

plt.semilogx(
    KY_div_XT_vals,
    mutual_info_vals_list[0] / max(mutual_info_vals_list[0]),
    **PLOT_STYLES['info'],
    label='Mutual info.'
)

plt.semilogx(
    KY_div_XT_vals,
    noise_list[0]/max(noise_list[0]),
    **PLOT_STYLES['noise'],
    label='Noise')

X_tot_str = format_sci(X_tot)
Y_tot_str = format_sci(Y_tot)
#K_X_str = format_sci(K_X)

plt.show()

