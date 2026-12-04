#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed May 27 20:45:18 2026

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


#%% DIRECTORIOS PARA IMPORTAR Y EXPORTAR


DATA_DIR_VAR_KX = '/home/david/Documentos/Doctorado/Proyecto investigación/Proyecto/data/activation_KY_scan/vary_Xtot'

EXPORT_DIR = "/home/david/Documentos/Doctorado/Proyecto investigación/Proyecto/figures"

#%% CARGAR ARCHIVOS DE DATOS

folder = 'Xtot_1e-10'

params = np.load(f"{DATA_DIR_VAR_KX}/{folder}/params.npz")

dr_curves_data = np.load(f'{DATA_DIR_VAR_KX}/{folder}/dose_response_curves.npz')

stoch_data = np.load(f'{DATA_DIR_VAR_KX}/{folder}/stochastic.npz', allow_pickle=True)

#%% IMPORTAR VARIABLES

# Parámetros
VOL = params['VOL']
X_tot = params['X_tot']
Y_tot = params['Y_tot']
num_signals = params['num_signals']
S_vals = params['S_vals']
K_Y_vals = params['K_Y_vals']

# Curvas dosis-respuesta
K_X = dr_curves_data['K_X']
Xa_curve_norm = dr_curves_data['Xa_curve_norm']
Ya_curves_norm_max = dr_curves_data['Ya_curves_norm_max']
Ya_curves_norm_tot = dr_curves_data['Ya_curves_norm_tot']

# Estocástico
reactions = stoch_data['reactions']
signal_space = stoch_data['signal_space']
P_Ya_given_S = stoch_data['P_Ya_given_S']

#%% DEFINIMOS EJE PARA GRAFAR

KY_div_XT_vals = K_Y_vals/X_tot

#%% DORA NORM TOT Y MAX


# Medidas de DoRA normalizadas por tot
DoRA_vals_norm_tot = dr.DoRA_metric(Ya_curves_norm_tot, Xa_curve_norm)

# Medidas de DoRA normalizadas por max
DoRA_vals_norm_max = dr.DoRA_metric(Ya_curves_norm_max, Xa_curve_norm)

#%% CALCULAR INFORMACIÓN MUTUA PARA CADA K_Y

# Convertir espacio de señales [S10,S90] a partículas
signal_space_particles = stoch.convert_to_particles(signal_space, VOL)


mutual_info_vals = []

# Definimos P(S)
P_S = {s: 1 / num_signals for s in signal_space_particles}

for k, _ in enumerate(K_Y_vals):

    # Calculamos P(S,R) a partir de P(S) y P(R|S)
    P_SR = info.joint_probability(P_S, P_Ya_given_S[k])

    # Calculamos P(R) a partir de P(S,R)
    P_R = info.marginalize_response(P_SR)

    mutual_info_vals.append(info.mutual_information(P_S, P_R, P_SR))



#%% CALCULAR RANGO DE RESPUESTA Y RUIDO

resp_range = distr.response_range_from_distributions(P_Ya_given_S)
noise = distr.average_fano_from_distributions(P_Ya_given_S)


#%%

def format_sci(x):
    return f"{x:.0e}".replace("e-0", "e-").replace("e+0", "e+")

#%% DEFINIR TAMAÑOS DE PLOTS

# Tamaño de las figuras
FIGSIZE_INDIV = (8, 6)

#%% GRAFICAR DISTRIBUCIONES PARA CADA VALOR DE K_Y

for i, KY in enumerate(K_Y_vals):
    if i % 2:
        X_T_partic = stoch.convert_to_particles(X_tot, VOL)
        Y_T_partic = stoch.convert_to_particles(Y_tot, VOL)
        K_X_partic = stoch.convert_to_particles(K_X, VOL)
        K_Y_partic = stoch.convert_to_particles(KY, VOL)
        plt.figure(figsize=FIGSIZE_INDIV)
        for dist in P_Ya_given_S[i]:
            x = sorted(dist.keys())
            y = [dist[k] for k in x]
            plt.fill_between(x, y, alpha=0.3)
        plt.xlabel('Valores')
        plt.ylabel('Probabilidad')
        plt.title('Distribuciones de probabilidad ($Y^*_{{SS}_\max}$)\n'
                  f'$X_T$: {X_T_partic}, '
                  f'$Y_T$:{Y_T_partic}, ' 
                  f'$K_X$:{K_X_partic}, ' 
                  f'$K_Y$:{K_Y_partic}'
                  )
        plt.show()

#%% ENCONTRAR LOS PUNTOS MÁXIMOS

idx_max_dora = np.argmax(DoRA_vals_norm_tot)
idx_max_info = np.argmax(mutual_info_vals)
idx_max_range = np.argmax(resp_range)

# mínimo del ruido
idx_min_noise = np.argmin(noise)

#%% GRAFICAR DISTRIBUCIONES DE LOS PUNTOS MÁXIMOS

for i, KY in enumerate(K_Y_vals):
    plt.figure(figsize=FIGSIZE_INDIV)
    X_T_partic = stoch.convert_to_particles(X_tot, VOL)
    Y_T_partic = stoch.convert_to_particles(Y_tot, VOL)
    K_X_partic = stoch.convert_to_particles(K_X, VOL)
    K_Y_partic = stoch.convert_to_particles(KY, VOL)
    if i == idx_max_info:
        for dist in P_Ya_given_S[i]:
            x = sorted(dist.keys())
            y = [dist[k] for k in x]
            plt.fill_between(x, y, alpha=0.3)
            plt.title(f'Max info: $K_Y/X_T$ = {KY/X_tot}\n'
                      f'$X_T$: {X_T_partic}, '
                      f'$Y_T$:{Y_T_partic}, ' 
                      f'$K_X$:{K_X_partic}, ' 
                      f'$K_Y$:{K_Y_partic}'
                      )
    if i == idx_max_dora:
        for dist in P_Ya_given_S[i]:
            x = sorted(dist.keys())
            y = [dist[k] for k in x]
            plt.fill_between(x, y, alpha=0.3)
            plt.title(f'Max DoRA: $K_Y/X_T$ = {KY/X_tot}\n'
                  f'$X_T$: {X_T_partic}, '
                  f'$Y_T$:{Y_T_partic}, ' 
                  f'$K_X$:{K_X_partic}, ' 
                  f'$K_Y$:{K_Y_partic}'
                  )
    if i == idx_max_range:
        for dist in P_Ya_given_S[i]:
            x = sorted(dist.keys())
            y = [dist[k] for k in x]
            plt.fill_between(x, y, alpha=0.3)
            plt.title(f'Max range: $K_Y/X_T$ = {KY/X_tot}\n'
                  f'$X_T$: {X_T_partic}, '
                  f'$Y_T$:{Y_T_partic}, ' 
                  f'$K_X$:{K_X_partic}, ' 
                  f'$K_Y$:{K_Y_partic}'
                  )
    if i == idx_min_noise:
        for dist in P_Ya_given_S[i]:
            x = sorted(dist.keys())
            y = [dist[k] for k in x]
            plt.fill_between(x, y, alpha=0.3)
            plt.title(f'Min noise: $K_Y/X_T$ = {KY/X_tot}\n'
                  f'$X_T$: {X_T_partic}, '
                  f'$Y_T$:{Y_T_partic}, ' 
                  f'$K_X$:{K_X_partic}, ' 
                  f'$K_Y$:{K_Y_partic}'
                  )
    plt.show()

#%%

def overlap(dist1, dist2):

    states = set(dist1.keys()) | set(dist2.keys())

    return sum(
        min(dist1.get(s, 0), dist2.get(s, 0))
        for s in states
    )


mean_overlaps_list = []

for i, distribs in enumerate(P_Ya_given_S):
    # print(distribs)

    overlaps = []

    for i in range(len(distribs)-1):
    
        ov = overlap(distribs[i], distribs[i+1])
    
        overlaps.append(ov)
    
    mean_overlap = np.mean(overlaps)
    mean_overlaps_list.append(mean_overlap)

#%% GRAFICAR CON RESPECTO A K_Y/X_T


# Cociente rango/ruido sin normalizar
# range_to_noise = resp_range_list[1]/noise_list[1]

# Cociente rango/ruid normalizado
range_norm = resp_range / max(resp_range)
noise_norm = noise / max(noise)
range_to_noise = range_norm/noise_norm

x_dora  = KY_div_XT_vals[idx_max_dora]
x_info  = KY_div_XT_vals[idx_max_info]
x_range = KY_div_XT_vals[idx_max_range]

y_dora  = DoRA_vals_norm_tot[idx_max_dora]
y_info  = (mutual_info_vals / max(mutual_info_vals))[idx_max_info]
y_range = (resp_range / max(resp_range))[idx_max_range]


plt.figure(figsize=FIGSIZE_INDIV)

plt.semilogx(
    KY_div_XT_vals,
    DoRA_vals_norm_tot,
    **PLOT_STYLES_RELATIONS['dora_tot'],
    label='DoRA (Norm. $Y_T$)'
)

plt.semilogx(
    KY_div_XT_vals,
    mutual_info_vals / max(mutual_info_vals),
    **PLOT_STYLES_RELATIONS['info'],
    label='Mutual info.'
)

plt.semilogx(
    KY_div_XT_vals,
    resp_range / max(resp_range),
    **PLOT_STYLES_RELATIONS['range'],
    label='Response range'
)

plt.semilogx(
    KY_div_XT_vals,
    noise / max(noise),
    **PLOT_STYLES_RELATIONS['noise'],
    label='Noise'
)


# plt.semilogx(
#     KY_div_XT_vals,
#     mean_overlaps_list / max(mean_overlaps_list),
#     #**PLOT_STYLES_RELATIONS['noise'],
#     label='Noise'
# )

# plt.semilogx(
#     KY_div_XT_vals,
#     range_to_noise/max(range_to_noise)
# )


xmin = min(KY_div_XT_vals)

plt.vlines(x_dora, 0, y_dora,
           colors=PLOT_STYLES_RELATIONS['dora_tot']['color'],
           linestyles='dashed')

plt.vlines(x_info, 0, y_info,
           colors=PLOT_STYLES_RELATIONS['info']['color'],
           linestyles='dashed')

plt.vlines(x_range, 0, y_range,
           colors=PLOT_STYLES_RELATIONS['range']['color'],
           linestyles='dashed')


# =========================
# OPCIONAL: marcar máximos
# =========================

plt.scatter(x_dora, y_dora,
            color=PLOT_STYLES_RELATIONS['dora_tot']['color']
)

plt.scatter(x_info, y_info,
            color=PLOT_STYLES_RELATIONS['info']['color']
)

plt.scatter(x_range, y_range,
            color=PLOT_STYLES_RELATIONS['range']['color']
)

plt.xlabel(r"$K_Y/X_T$")

plt.show()

#%% GRAFICAR CON RESPECTO A K_Y



plt.figure(figsize=FIGSIZE_INDIV)

plt.semilogx(
    K_Y_vals,
    DoRA_vals_norm_tot,
    **PLOT_STYLES_RELATIONS['dora_tot'],
    label='DoRA (Norm. $Y_T$)'
)

plt.semilogx(
    K_Y_vals,
    mutual_info_vals / max(mutual_info_vals),
    **PLOT_STYLES_RELATIONS['info'],
    label='Mutual info.'
)

plt.semilogx(
    K_Y_vals,
    resp_range / max(resp_range),
    **PLOT_STYLES_RELATIONS['range'],
    label='Response range'
)

plt.semilogx(
    K_Y_vals,
    noise / max(noise),
    **PLOT_STYLES_RELATIONS['noise'],
    label='Noise'
)

plt.xlabel(r"$K_Y$")

plt.show()
