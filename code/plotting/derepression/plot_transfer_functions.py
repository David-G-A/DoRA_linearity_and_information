#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Dec  3 15:31:02 2026

@author: david
"""

#%%

import sys

PROJECT_DIR = (
    '/home/david/Documentos/Doctorado/Proyecto investigación/Proyecto'
)
SCRIPTS_DIR = f'{PROJECT_DIR}/scripts'

sys.path.append(SCRIPTS_DIR)
# import functions.distributions as distr
# import functions.information as info
# import functions.stochastic as stoch
import functions.dose_response as dr

# from plotting.style import PLOT_STYLES_RELATIONS, FONT_SIZES

# Python libraries
import numpy as np
import matplotlib.pyplot as plt


#%% DIRECTORIOS PARA IMPORTAR Y EXPORTAR


DATA_DIR_VAR_KX = '/home/david/Documentos/Doctorado/Proyecto investigación/Proyecto/data/derepression/vary_KX'

EXPORT_DIR = '/home/david/Documentos/Doctorado/Proyecto investigación/Proyecto/figures'

#%% CARGAR ARCHIVOS DE DATOS

folder = 'KX_1e-7'

params = np.load(
    f"{DATA_DIR_VAR_KX}/{folder}/params.npz"
)

dr_curves_data = np.load(
    f'{DATA_DIR_VAR_KX}/{folder}/dose_response_curves.npz'
)

stoch_data = np.load(
    f'{DATA_DIR_VAR_KX}/{folder}/stochastic.npz',
    allow_pickle=True
)


#%% IMPORTAR VARIABLES

# Parámetros
VOL = params['VOL']
X_tot = params['X_tot']
Y_tot = params['Y_tot']

# Curvas dosis-respuesta
S_vals = dr_curves_data['S_vals']
K_X = dr_curves_data['K_X']
K_Y_vals = dr_curves_data['K_Y_vals']
Xa_curve = dr_curves_data['Xa_curve']
Ya_curves = dr_curves_data['Ya_curves']

# Estocástico
signal_space = stoch_data['signal_space']
P_Ya_given_S = stoch_data['P_Ya_given_S']
num_signals = stoch_data['num_signals']

#%% DEFINIMOS EJE PARA GRAFICAR

KY_div_XT_vals = K_Y_vals / X_tot


#%% NORMALIZACIÓN DE CURVAS DOSIS-RESPUESTA

Xa_curve_norm = dr.normalize_curve(
    Xa_curve,
    scheme='total_range',
    total=X_tot
)


Ya_norm_range = np.empty_like(Ya_curves, dtype=float)
Ya_norm_tot = np.empty_like(Ya_curves, dtype=float)

for i in range(Ya_curves.shape[0]):

    curve = Ya_curves[i, :]

    # Normalización por rango efectivo
    Ya_norm_range[i, :] = dr.normalize_curve(
        curve,
        scheme="effective_range"
    )

    # Normalización por proteína total
    Ya_norm_tot[i, :] = dr.normalize_curve(
        curve,
        scheme="total_range",
        total=Y_tot
    )


#%% CÁLCULO DE DORA

# DoRA para cada valor de K_Y
DoRA_norm_range = np.array([
    dr.DoRA_metric(curve, Xa_curve_norm)
    for curve in Ya_norm_range
])

DoRA_norm_tot = np.array([
    dr.DoRA_metric(curve, Xa_curve_norm)
    for curve in Ya_norm_tot
])

#%% IDENTIFICAR LOS KY CON MAYOR DORA

idx_dora_range = np.argmax(DoRA_norm_range)
KY_max_dora_range = K_Y_vals[idx_dora_range]

idx_dora_tot = np.argmax(DoRA_norm_tot)
KY_max_dora_tot = K_Y_vals[idx_dora_tot]


#%% SELECCIÓN DE CURVAS PARA GRAFICAR

# Índices de máxima linealidad para cada normalización
idx_max_linearity_range = len(K_Y_vals) - 1
idx_max_linearity_tot = len(K_Y_vals) - 18

# Curvas adicionales: mismo conjunto para ambas gráficas
idx_extra = np.linspace(
    25, idx_max_linearity_tot, 5, dtype=int
)

# Índices finales, sin duplicados
idx_plot_range = sorted(set(
    idx_extra.tolist() +
    [idx_dora_range, idx_max_linearity_range]
))

idx_plot_tot = sorted(set(
    idx_extra.tolist() +
    [idx_dora_tot, idx_max_linearity_tot]
))

#%% FUNCIONES DE TRANSFERENCIA: NORMALIZACIÓN POR RANGO EFECTIVO

fig, ax = plt.subplots(figsize=(7, 6))

# Escala de grises para curvas adicionales
gray_values = np.linspace(0.75, 0.35, len(idx_plot_range))

for i, gray in zip(idx_plot_range, gray_values):

    if i in [idx_dora_range, idx_max_linearity_range]:
        continue

    ax.plot(
        Xa_curve_norm,
        Ya_norm_range[i],
        color=str(gray),
        linewidth=1.7,
        zorder=1
    )

# Máxima DoRA
ax.plot(
    Xa_curve_norm,
    Ya_norm_range[idx_dora_range],
    color='tab:blue',
    linewidth=2.8,
    label='Maximum DoRA',
    zorder=3
)

# Máxima linealidad
ax.plot(
    Xa_curve_norm,
    Ya_norm_range[idx_max_linearity_range],
    color='tab:red',
    linestyle='--',
    linewidth=2.8,
    label='Maximum linearity',
    zorder=4
)

ax.set_xlabel(r'Normalized occupancy')
ax.set_ylabel('Normalized response')
ax.set_title('Effective-range normalization')

ax.set_xlim(0, 1)
ax.set_ylim(0, 1)

# ax.grid(alpha=0.3)
ax.legend()

plt.tight_layout()

fig.savefig(
    f"{EXPORT_DIR}/derepression/transfer_function_effective_range.pdf",
    format="pdf",
    bbox_inches="tight",  # recorta espacios en blanco
    dpi=300
)

plt.show()


#%% FUNCIONES DE TRANSFERENCIA: NORMALIZACIÓN POR PROTEÍNA TOTAL

fig, ax = plt.subplots(figsize=(7, 6))

# Escala de grises para curvas adicionales
gray_values = np.linspace(0.75, 0.35, len(idx_plot_tot))

for i, gray in zip(idx_plot_tot, gray_values):

    if i in [idx_dora_tot, idx_max_linearity_tot]:
        continue

    ax.plot(
        Xa_curve_norm,
        Ya_norm_tot[i],
        color=str(gray),
        linewidth=1.7,
        zorder=1
    )

# Máxima DoRA
ax.plot(
    Xa_curve_norm,
    Ya_norm_tot[idx_dora_tot],
    color='tab:blue',
    linewidth=2.8,
    label='Maximum DoRA',
    zorder=3
)

# Máxima linealidad
ax.plot(
    Xa_curve_norm,
    Ya_norm_tot[idx_max_linearity_tot],
    color='tab:red',
    linestyle='--',
    linewidth=2.8,
    label='Maximum linearity',
    zorder=4
)

ax.set_xlabel(r'Normalized occupancy')
ax.set_ylabel(r'Normalized response')
ax.set_title('Total-protein normalization')

ax.set_xlim(0, 1)
ax.set_ylim(bottom=0)

# ax.grid(alpha=0.3)
ax.legend()

plt.tight_layout()

fig.savefig(
    f"{EXPORT_DIR}/derepression/transfer_function_total_protein.pdf",
    format="pdf",
    bbox_inches="tight",  # recorta espacios en blanco
    dpi=300
)

plt.show()


#%% CURVAS DOSIS-RESPUESTA PARA MÁXIMA DORA Y MÁXIMA LINEALIDAD

def plot_selected_dose_response(
    S_vals,
    # Ya_curves,
    Ya_curves_norm,
    K_Y_vals,
    idx_dora,
    idx_linearity,
    title,
    ax=None
):

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 6))

    # Curva de máxima DoRA (norm)
    ax.semilogx(
        S_vals,
        Ya_curves_norm[idx_dora],
        color='tab:blue',
        linewidth=2.8,
        label=(
            f'Maximum DoRA '
            f'($K_Y/X_T={K_Y_vals[idx_dora]/X_tot:.2g}$)'
        ),
        zorder=3
    )

    # Curva de máxima linealidad (norm)
    ax.semilogx(
        S_vals,
        Ya_curves_norm[idx_linearity],
        color='tab:red',
        linestyle='--',
        linewidth=2.8,
        label=(
            f'Maximum linearity '
            f'($K_Y/X_T={K_Y_vals[idx_linearity]/X_tot:.2g}$)'
        ),
        zorder=4
    )

    ax.set_xlabel('Signal concentration')
    ax.set_ylabel('Normalized response')
    ax.set_title(title)

    ax.set_ylim(0, 1)
    ax.legend(frameon=False)

    return ax


#%% NORMALIZACIÓN POR RANGO EFECTIVO

fig, ax = plt.subplots(figsize=(7, 6))

plot_selected_dose_response(
    S_vals,
    Ya_norm_range,
    K_Y_vals,
    idx_dora_range,
    idx_max_linearity_range,
    title='Effective-range normalization',
    ax=ax
)

plt.tight_layout()

fig.savefig(
    f'{EXPORT_DIR}/derepression/dose_response_selected_effective_range.pdf',
    format='pdf',
    bbox_inches='tight',
    dpi=300
)

plt.show()


#%% NORMALIZACIÓN POR RANGO TOTAL

fig, ax = plt.subplots(figsize=(7, 6))

plot_selected_dose_response(
    S_vals,
    Ya_norm_tot,
    K_Y_vals,
    idx_dora_tot,
    idx_max_linearity_tot,
    title='Total-range normalization',
    ax=ax
)

plt.tight_layout()

fig.savefig(
    f'{EXPORT_DIR}/derepression/dose_response_selected_total_range.pdf',
    format='pdf',
    bbox_inches='tight',
    dpi=300
)

plt.show()

#%%

#%% CURVAS DOSIS-RESPUESTA SIN NORMALIZAR

def plot_selected_dose_response_raw(
    S_vals,
    Ya_curves,
    K_Y_vals,
    idx_dora,
    idx_linearity,
    title,
    ax=None
):

    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 6))

    # Curva de máxima DoRA
    ax.semilogx(
        S_vals,
        Ya_curves[idx_dora],
        color='tab:blue',
        linewidth=2.8,
        label=(
            f'Maximum DoRA '
            f'($K_Y/X_T={K_Y_vals[idx_dora]/X_tot:.2g}$)'
        ),
        zorder=3
    )

    # Curva de máxima linealidad
    ax.semilogx(
        S_vals,
        Ya_curves[idx_linearity],
        color='tab:red',
        linestyle='--',
        linewidth=2.8,
        label=(
            f'Maximum linearity '
            f'($K_Y/X_T={K_Y_vals[idx_linearity]/X_tot:.2g}$)'
        ),
        zorder=4
    )

    ax.set_xlabel('Signal concentration')
    ax.set_ylabel(r'Downstream response ($Y^*$)')
    ax.set_title(title)

    ax.set_ylim(bottom=0)
    ax.legend(frameon=False)

    return ax


#%% CURVAS SIN NORMALIZAR: NORMALIZACIÓN POR RANGO EFECTIVO

fig, ax = plt.subplots(figsize=(7, 6))

plot_selected_dose_response_raw(
    S_vals,
    Ya_curves,
    K_Y_vals,
    idx_dora_range,
    idx_max_linearity_range,
    title='Unnormalized response',
    ax=ax
)

plt.tight_layout()


plt.show()


#%% CURVAS SIN NORMALIZAR: NORMALIZACIÓN POR RANGO TOTAL

fig, ax = plt.subplots(figsize=(7, 6))

plot_selected_dose_response_raw(
    S_vals,
    Ya_curves,
    K_Y_vals,
    idx_dora_tot,
    idx_max_linearity_tot,
    title='Unnormalized response',
    ax=ax
)

plt.tight_layout()

# fig.savefig(
#     f'{EXPORT_DIR}/derepression/dose_response_without_normalization.pdf',
#     format='pdf',
#     bbox_inches='tight',
#     dpi=300
# )

# plt.show()

#%%

#%% CURVAS DOSIS-RESPUESTA SIN NORMALIZAR CON REFERENCIA Y_T

# Índice del valor K_Y/X_T más cercano a 11
idx_KY_11 = np.argmin(np.abs(KY_div_XT_vals - 11))

fig, ax = plt.subplots(figsize=(7, 6))

# Curva de máxima DoRA
ax.semilogx(
    S_vals,
    Ya_curves[idx_dora_tot],
    color='tab:blue',
    linewidth=2.8,
    label=(
        f'Maximum DoRA '
        f'($K_Y/X_T={KY_div_XT_vals[idx_dora_tot]:.2g}$)'
    ),
    zorder=3
)

# Curva para K_Y/X_T cercano a 11
ax.semilogx(
    S_vals,
    Ya_curves[idx_KY_11],
    color='tab:red',
    linestyle='--',
    linewidth=2.8,
    label=(
        f'$K_Y/X_T={KY_div_XT_vals[idx_KY_11]:.2g}$'
    ),
    zorder=4
)

# Línea de referencia: proteína total Y_T
ax.axhline(
    y=Y_tot,
    color='black',
    linestyle=':',
    linewidth=1.8,
    label=r'$Y_T$',
    zorder=2
)

ax.set_xlabel('Signal concentration')
ax.set_ylabel(r'Downstream response ($Y^*$)')
ax.set_title('Unnormalized response')

ax.set_ylim(bottom=0)
ax.legend(frameon=False)

plt.tight_layout()

fig.savefig(
    f'{EXPORT_DIR}/derepression/dose_response_without_normalization.pdf',
    format='pdf',
    bbox_inches='tight',
    dpi=300
)

plt.show()