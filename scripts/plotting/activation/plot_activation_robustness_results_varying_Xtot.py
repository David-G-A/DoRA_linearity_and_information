#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri May 22 23:51:56 2026

@author: david
"""

#%%

import sys
from pathlib import Path

# Raíz del proyecto
PROJECT_DIR = Path(
    '/home/david/Documentos/Doctorado/Proyecto investigación/Proyecto'
)

# Subdirectorios del proyecto
SCRIPTS_DIR = PROJECT_DIR / 'scripts'
DATA_DIR = PROJECT_DIR / 'data'
FIGURES_DIR = PROJECT_DIR / 'figures'

# Agregar el directori de scripts a Python
sys.path.append(str(SCRIPTS_DIR))

# Importar funciones del proyecto
import functions.distributions as distr
import functions.information as info
import functions.stochastic as stoch
import functions.dose_response as dr

# from plotting.style import PLOT_STYLES_RELATIONS, FONT_SIZES

# Librerías de Python
import numpy as np
import matplotlib.pyplot as plt


#%% DIRECTORIOS PARA CARGAR DATOS Y EXPORTAR FIGURAS

# Directorio de datos
DATA_DIR_VAR_Xtot = DATA_DIR / 'activation' / 'vary_Xtot'

# Directorio de figuras
EXPORT_DIR = FIGURES_DIR / 'activation'
EXPORT_DIR.mkdir(parents=True, exist_ok=True)


#%% CARGAR ARCHIVOS DE DATOS

# folders = ['Xtot_1e-6', 'Xtot_1e-7', 'Xtot_1e-8']
folders = ['Xtot_1e-8']

params_list = [
    np.load(DATA_DIR_VAR_Xtot / folder / 'params.npz')
    for folder in folders
]

dr_curves_data_list = [
    np.load(DATA_DIR_VAR_Xtot / folder / 'dose_response_curves.npz')
    for folder in folders
]

stoch_data_list = [
    np.load(
        DATA_DIR_VAR_Xtot / folder / 'stochastic.npz',
        allow_pickle=True
    )
    for folder in folders
]


#%% IMPORTAR VARIABLES

# Parámetros
VOL = params_list[0]['VOL']
X_tot_list = [param['X_tot'] for param in params_list]
Y_tot = params_list[0]['Y_tot']

# Curvas dosis-respuesta
K_X = dr_curves_data_list[0]['K_X']

K_Y_vals_list = [
    curve['K_Y_vals'] for curve in dr_curves_data_list
]

Xa_curves_list = [
    curve['Xa_curve'] for curve in dr_curves_data_list
]

Ya_curves_list = [
    curve['Ya_curves'] for curve in dr_curves_data_list
]

# Estocástico
signal_space_list = [
    stoch['signal_space'] for stoch in stoch_data_list
]

P_Ya_given_S_list = [
    stoch['P_Ya_given_S'] for stoch in stoch_data_list
]

num_signals = stoch_data_list[0]['num_signals']


#%% DEFINIMOS EJE PARA GRAFICAR

KY_div_XT_vals_list = [
    K_Y_vals / X_tot
    for K_Y_vals, X_tot in zip(K_Y_vals_list, X_tot_list)
]


#%% NORMALIZACIÓN DE CURVAS DOSIS-RESPUESTA

#--- Receptor ---
Xa_curve_norm_list = [
    dr.normalize_curve(
        curve,
        scheme='total_range',
        total=X_tot
    )
    for curve, X_tot in zip(Xa_curves_list, X_tot_list)
]


#--- Respuesta ---
Ya_curves_norm_effect_list = []
Ya_curves_norm_tot_list = []

for Ya_obs in Ya_curves_list:

    Ya_obs = np.asarray(Ya_obs)

    Ya_norm_effect = np.empty_like(Ya_obs, dtype=float)
    Ya_norm_tot = np.empty_like(Ya_obs, dtype=float)

    for i in range(Ya_obs.shape[0]):

        curve = Ya_obs[i, :]

        # Normalización por rango efectivo
        Ya_norm_effect[i, :] = dr.normalize_curve(
            curve,
            scheme='effective_range'
        )

        # Normalización por rango total
        Ya_norm_tot[i, :] = dr.normalize_curve(
            curve,
            scheme='total_range',
            total=Y_tot
        )

    Ya_curves_norm_effect_list.append(Ya_norm_effect)
    Ya_curves_norm_tot_list.append(Ya_norm_tot)


#%% DORA NORM TOT Y MAX

# Medidas de DoRA normalizadas por total-range
DoRA_vals_norm_tot_list = [
    dr.DoRA_metric(i, j)
    for i, j in zip(Ya_curves_norm_tot_list, Xa_curve_norm_list)
]

# Medidas de DoRA normalizadas por effective-range
DoRA_vals_norm_effect_list = [
    dr.DoRA_metric(i, j)
    for i, j in zip(Ya_curves_norm_effect_list, Xa_curve_norm_list)
]


#%% CALCULAR INFORMACIÓN MUTUA PARA CADA K_Y

# Convertir espacio de señales a partículas
signal_space_particles_list = [
    stoch.convert_to_particles(space, VOL)
    for space in signal_space_list
]


mutual_info_vals_list = []

for ssp, P_Ya_given_S in zip(signal_space_particles_list, P_Ya_given_S_list):

    mutual_info_vals = []

    # Definimos P(S)
    P_S = {s: 1 / num_signals for s in ssp}

    for k, _ in enumerate(P_Ya_given_S):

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

    resp_range_per_KY = []
    noise_per_KY = []

    for distributions_per_KY in P_Ya_given_S:

        range_resp = distr.response_range_from_distributions(
            distributions_per_KY
        )

        noise = distr.average_fano_from_distributions(
            distributions_per_KY
        )

        resp_range_per_KY.append(range_resp)
        noise_per_KY.append(noise)

    resp_range_list.append(resp_range_per_KY)
    noise_list.append(noise_per_KY)


#%%

def format_sci(x):
    return f'{x:.0e}'.replace('e-0', 'e-').replace('e+0', 'e+')


#%% DEFINIR TAMAÑOS DE PLOTS

# Tamaño de las figuras
FIGSIZE_INDIV = (8, 6)
FIGSIZE_PANEL = (12, 4)


#%% TODAS LAS GRÁFICAS JUNTAS

fig, axes = plt.subplots(
    1, len(X_tot_list),
    figsize=FIGSIZE_PANEL,
    sharey=True
)

# Para que pueda graficar solo un panel
axes = np.atleast_1d(axes)

for i, X_tot in enumerate(X_tot_list):

    ax = axes[i]

    # DoRA total-range
    ax.semilogx(
        KY_div_XT_vals_list[i],
        DoRA_vals_norm_tot_list[i] / np.max(DoRA_vals_norm_tot_list[i]),
        # **PLOT_STYLES_RELATIONS['dora_tot'],
        label='DoRA (Total-range norm.)'
    )

    # DoRA effective-range
    ax.semilogx(
        KY_div_XT_vals_list[i],
        DoRA_vals_norm_effect_list[i] / np.max(DoRA_vals_norm_effect_list[i]),
        # **PLOT_STYLES_RELATIONS['dora_max'],
        label='DoRA (Effective-range norm.)'
    )

    # Information
    ax.semilogx(
        KY_div_XT_vals_list[i],
        mutual_info_vals_list[i] / np.max(mutual_info_vals_list[i]),
        # **PLOT_STYLES_RELATIONS['info'],
        label='Mutual information'
    )

    # Response range
    ax.semilogx(
        KY_div_XT_vals_list[i],
        resp_range_list[i] / np.max(resp_range_list[i]),
        # **PLOT_STYLES_RELATIONS['range'],
        label='Response range'
    )

    # Noise
    ax.semilogx(
        KY_div_XT_vals_list[i],
        noise_list[i] / np.max(noise_list[i]),
        #**PLOT_STYLES_RELATIONS['noise'],
        label='Noise'
    )

    X_tot_str = format_sci(X_tot)
    Y_tot_str = format_sci(Y_tot)
    K_X_str = format_sci(K_X)

    ax.set_xlabel(r'$K_Y/X_T$')
    ax.set_title(
        rf'$X_T$:{X_tot_str}, '
        rf'$Y_T$:{Y_tot_str}, '
        rf'$K_X$:{K_X_str}'
    )


axes[0].set_ylabel('Normalized value')

handles, labels = axes[0].get_legend_handles_labels()

# Una sola leyenda para toda la figura
fig.legend(
    handles,
    labels,
    loc='lower center',
    ncol=6,
    bbox_to_anchor=(0.5, -0.15)
)

fig.tight_layout()

# fig.savefig(
#     f'{EXPORT_DIR}/activation_robustness_results_varying_Xtot.pdf',
#     format='pdf',
#     bbox_inches='tight',  # recorta espacios en blanco
#     dpi=300
# )

plt.show()


#%%

# Inspeccionar metadatos de params
for i, params in enumerate(params_list):
    print(f'\n--- Parámetros: {folders[i]} ---')

    print('Variables almacenadas:')
    print(params.files)

    for key in params.files:
        print(f'\n{key}:')
        print(params[key])
        

# Inspeccionar metadatos de params
for i, params in enumerate(stoch_data_list):
    print(f'\n--- Parámetros: {folders[i]} ---')

    print('Variables almacenadas:')
    print(params.files)

    for key in params.files:
        print(f'\n{key}:')
        print(params[key])