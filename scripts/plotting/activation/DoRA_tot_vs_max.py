#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed May 20 20:14:40 2026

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
from plotting.style import PLOT_STYLES_RELATIONS, FONT_SIZES

# Python libraries
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
import matplotlib.cm as cm
from collections import defaultdict

#%% PARÁMETROS PARA LAS FIGURAS

plt.rcParams.update({
    "axes.titlesize": FONT_SIZES["title"],
    "axes.labelsize": FONT_SIZES["label"],
    "xtick.labelsize": FONT_SIZES["tick"],
    "ytick.labelsize": FONT_SIZES["tick"],
    "legend.fontsize": FONT_SIZES["legend"]
})


FIGSIZE_MAIN = (8, 6)
FIGSIZE_SINGLE = (4, 3)


#%% CARGAR ARCHIVOS DE DATOS

DATA_DIR_VAR_KX = '/home/david/Documentos/Doctorado/Proyecto investigación/Proyecto/data/activation/vary_KX'

folder = 'KX_1e-8'

params = np.load(f'{DATA_DIR_VAR_KX}/{folder}/params.npz')


dr_curves_data = np.load(
    f'{DATA_DIR_VAR_KX}/{folder}/dose_response_curves.npz'
)

stoch_data = np.load(
    f'{DATA_DIR_VAR_KX}/{folder}/stochastic.npz',
    allow_pickle=True,
)


#%% IMPORTAR VARIABLES

# Parámetros
VOL = params['VOL']
X_tot = params['X_tot']
Y_tot = params['X_tot']
num_signals = params['num_signals']
S_vals = params['S_vals']
K_Y_vals = params['S_vals']

# Curvas dosis-respuesta
K_X = dr_curves_data['K_X']
K_Y_vals = dr_curves_data['K_Y_vals']
Xa_curve_norm = dr_curves_data['Xa_curve_norm']
Ya_curves_norm_max = dr_curves_data['Ya_curves_norm_max']
Ya_curves_norm_tot = dr_curves_data['Ya_curves_norm_tot']

# Estocástico
#K_Y_vals = stoch_data['K_Y_vals']
#signal_space = stoch_data['signal_space']
#P_Ya_given_S = stoch_data['P_Ya_given_S']
#P_Ya_given_S_np = stoch_data['P_Ya_given_S_np']


#%% GRAFICAR CURVAS DoRA

KY_div_XT_vals = K_Y_vals/X_tot

DoRA_vals_norm_tot = dr.DoRA_metric(Ya_curves_norm_tot, Xa_curve_norm)
DoRA_vals_norm_max = dr.DoRA_metric(Ya_curves_norm_max, Xa_curve_norm)


fig = plt.figure(figsize=FIGSIZE_MAIN)
#fig = plt.figure(figsize=FIGSIZE_SINGLE)

plt.semilogx(KY_div_XT_vals, DoRA_vals_norm_tot,
             **PLOT_STYLES_RELATIONS['dora_tot'],
             label='Total-protein normalization')

plt.semilogx(KY_div_XT_vals,DoRA_vals_norm_max,
             **PLOT_STYLES_RELATIONS['dora_max'],
             label='Effective-range normalization')

plt.ylabel("Dose-response alignment (DoRA)")
plt.xlabel(r"$K_Y/X_T$")
plt.legend()

export_dir = "/home/david/Documentos/Doctorado/Proyecto investigación/Proyecto/figures"

fig.savefig(
    f"{export_dir}/DoRA_and_normalization_schemes.pdf",
    format="pdf",
    bbox_inches="tight",  # recorta espacios en blanco
    dpi=300
)


plt.show()


#%% Convertir espacio de señales [S10,S90] a partículas

# signal_space_particles = stoch.convert_to_particles(signal_space, VOL)


#%% Calcular información mutua para cada valor K_Y

# MI = []

# # Definimos P(S)
# P_S = {s: 1 / num_signals for s in signal_space_particles}

# for i, _ in enumerate(K_Y_vals):

#     # Calculamos P(S,R) a partir de P(S) y P(R|S)
#     P_SR = info.joint_probability(P_S, P_Ya_given_S[i])

#     # Calculamos P(R) a partir de P(S,R)
#     P_R = info.marginalize_response(P_SR)

#     MI.append(info.mutual_information(P_S, P_R, P_SR))



