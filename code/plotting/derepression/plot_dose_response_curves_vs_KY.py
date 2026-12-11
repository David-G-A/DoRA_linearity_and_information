#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Apr 27 13:24:16 2026

@author: david
"""

#%%

# import numpy as np
# import matplotlib.pyplot as plt
# import matplotlib.gridspec as gridspec
# import matplotlib.colors as mcolors
# import matplotlib.cm as cm

# directory_import = '/home/david/Documentos/Doctorado/Proyecto investigación/Proyecto/data/activation/vary_KX'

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
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
import matplotlib.cm as cm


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



#%% CARPETA CON LA QUE SE VA A ATRABAJAR

# folder = 'KX_1e-8'


# #%% CARGAR ARCHIVOS

# data_dr_curves = np.load(f'{directory_import}/{folder}/dose_response_curves.npz')

# print(data_dr_curves.files)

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

#%% IMPORTAR VARIABLES


# K_X = data_dr_curves['K_X']
# X_tot = data_dr_curves['X_tot']
# Y_tot = data_dr_curves['Y_tot']

# S_vals = data_dr_curves['S_vals']
# Xa_curve_norm = data_dr_curves['Xa_curve_norm']
# K_Y_vals = data_dr_curves['K_Y_vals']
# Ya_curves_norm_max = data_dr_curves['Ya_curves_norm_max']
# Ya_curves_norm_tot = data_dr_curves['Ya_curves_norm_tot']

# # K_Y/X_Tot
# K_Y_ratio = K_Y_vals / X_tot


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


#%% GRAFICAR CURVA DOSIS-RESPUESTA NORMALIZADA DE Xa


plt.semilogx(S_vals, Xa_curve_norm, linewidth=4, label='X*')
plt.xlabel('$log$ Dosis (Señal)', fontsize=15)
plt.ylabel('Respuesta (% $X_T$)', fontsize=15)
plt.title('Curva dosis-respuesta\n(receptor)', fontsize=18)
plt.legend(frameon=False)
plt.show()


#%% FUNCIONES PARA GRAFICAR CURVAS NORMALIZADAS DE Ya


def plot_norm_max(S_vals, Ya_norm_range, Xa_curve_norm,
                 K_Y_ratio, indices, cmap, norm, ax=None):

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 5))
        created_fig = True
    else:
        created_fig = False

    for idx in indices:
        color = cmap(norm(K_Y_ratio[idx]))
        ax.semilogx(S_vals, Ya_norm_range[idx],
                    color=color, linewidth=5)

    ax.semilogx(S_vals, Xa_curve_norm,
                linestyle='-', color='#0081a7', linewidth=5)

    ax.set_title('Effective-range normalization', fontsize=20)
    ax.set_xlabel('Log signal concentration', fontsize=20)
    ax.set_ylabel('Normalized response', fontsize=20)

    if created_fig:
        return fig


def plot_norm_tot(S_vals, Ya_norm_tot, Xa_curve_norm,
                  K_Y_ratio, indices, cmap, norm, ax=None):

    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 5))
        created_fig = True
    else:
        created_fig = False

    for idx in indices:
        color = cmap(norm(K_Y_ratio[idx]))
        ax.semilogx(S_vals, Ya_norm_tot[idx],
                    color=color, linewidth=5)

    ax.semilogx(S_vals, Xa_curve_norm,
                linestyle='-', color='#0081a7', linewidth=5)

    ax.set_title('Total-range normalization', fontsize=20)
    ax.set_xlabel('Log signal concentration', fontsize=20)
    ax.set_ylabel('Normalized response', fontsize=20)

    if created_fig:
        return fig


def add_colorbar(fig, ax_list, cmap, norm, label=r'$K_Y/X_T$'):

    cbar = fig.colorbar(
        plt.cm.ScalarMappable(norm=norm, cmap=cmap),
        ax=ax_list,
        orientation='vertical',
        fraction=0.035,
        pad=0.04
    )

    ticks = 10.0 ** np.arange(-3, 3)

    cbar.set_ticks(ticks)
    cbar.set_ticklabels([
        r'$10^{-3}$',
        r'$10^{-2}$',
        r'$10^{-1}$',
        r'$10^{0}$',
        r'$10^{1}$',
        r'$10^{2}$'
    ])

    cbar.set_label(label, fontsize=20)

    return cbar


#%% FIGURAS DE CURVAS DE Ya VARIANDO K_Y INDIVIDUALES


N = len(K_Y_vals)
num_samples = 5
indices = np.linspace(0, N - 1, num=num_samples, dtype=int)

# Colormap monocromático
base_color = (0.988, 0.639, 0.067)
colors = [
    (*base_color, alpha)
    for alpha in np.linspace(0.1, 1, N)
]
monochrome_cmap = mcolors.ListedColormap(colors)

# Normalización logarítmica
norm = mcolors.LogNorm(
    vmin=KY_div_XT_vals.min(),
    vmax=KY_div_XT_vals.max()
)

# Figuras individuales
fig1 = plot_norm_max(
    S_vals, Ya_norm_range, Xa_curve_norm,
    KY_div_XT_vals, indices, monochrome_cmap, norm
)

fig2 = plot_norm_tot(
    S_vals, Ya_norm_tot, Xa_curve_norm,
    KY_div_XT_vals, indices, monochrome_cmap, norm
)


#%% FIGURAS CURVAS DE Ya VARIANDO K_Y MOSAICO


N = len(K_Y_vals)
num_samples = 7
indices = np.linspace(0, N - 1, num=num_samples, dtype=int)
subset = KY_div_XT_vals[indices]

# Colormap monocromático
base_color = (0.988, 0.639, 0.067)
colors = [
    (*base_color, alpha)
    for alpha in np.linspace(0.1, 1, N)
]
monochrome_cmap = mcolors.ListedColormap(colors)

# Normalizador
norm = mcolors.LogNorm(
    vmin=KY_div_XT_vals.min(),
    vmax=KY_div_XT_vals.max()
)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

plot_norm_max(
    S_vals, Ya_norm_range, Xa_curve_norm,
    KY_div_XT_vals, indices, monochrome_cmap, norm, ax=axes[0]
)

plot_norm_tot(
    S_vals, Ya_norm_tot, Xa_curve_norm,
    KY_div_XT_vals, indices, monochrome_cmap, norm, ax=axes[1]
)

# Reservar espacio para las dos barras de color
fig.subplots_adjust(
    left=0.09,
    right=0.88,
    bottom=0.28,
    top=0.92,
    wspace=0.30
)

# Mapeo común para ambas barras
sm = plt.cm.ScalarMappable(cmap=monochrome_cmap, norm=norm)
sm.set_array([])

# Barra de color vertical (derecha)
cax_vertical = fig.add_axes([0.91, 0.28, 0.018, 0.64])

cbar_vertical = fig.colorbar(
    sm,
    cax=cax_vertical,
    orientation='vertical'
)

cbar_vertical.set_label(
    r'$K_Y/X_T$',
    fontsize=12,
    labelpad=10
)

# Barra de color horizontal (abajo)
cax_horizontal = fig.add_axes([0.25, 0.10, 0.50, 0.025])

cbar_horizontal = fig.colorbar(
    sm,
    cax=cax_horizontal,
    orientation='horizontal'
)

cbar_horizontal.set_label(
    r'$K_Y/X_T$',
    fontsize=12,
    labelpad=8
)

# Exportar figura
fig.savefig(
    f'{EXPORT_DIR}/derepression/dose_response_curves_varying_KY.pdf',
    format='pdf',
    bbox_inches='tight',
    dpi=300
)

plt.show()

#%%

#%% FIGURAS DE CURVAS DE Ya VARIANDO K_Y

N = len(K_Y_vals)
num_samples = 5
indices = np.linspace(0, N - 1, num=num_samples, dtype=int)

# Colormap monocromático
base_color = (0.988, 0.639, 0.067)
colors = [
    (*base_color, alpha)
    for alpha in np.linspace(0.1, 1, N)
]
monochrome_cmap = mcolors.ListedColormap(colors)

# Normalización logarítmica
norm = mcolors.LogNorm(
    vmin=KY_div_XT_vals.min(),
    vmax=KY_div_XT_vals.max()
)

# Figuras individuales, sin barra de color
fig1 = plot_norm_max(
    S_vals, Ya_norm_range, Xa_curve_norm,
    KY_div_XT_vals, indices, monochrome_cmap, norm
)

fig2 = plot_norm_tot(
    S_vals, Ya_norm_tot, Xa_curve_norm,
    KY_div_XT_vals, indices, monochrome_cmap, norm
)

export_dir = "/home/david/Documentos/Doctorado/Proyecto investigación/Proyecto/figures"

# # Guardar figuras individuales
# fig1.savefig(
#     f'{export_dir}/effective_range_normalization.png',
#     dpi=300, bbox_inches='tight'
# )

# fig2.savefig(
#     f'{export_dir}/total_protein_normalization.png',
#     dpi=300, bbox_inches='tight'
# )


#%% FIGURA CON BARRA DE COLOR HORIZONTAL

fig_cbar_h, ax_cbar_h = plt.subplots(figsize=(6, 0.5))


cbar_h = fig_cbar_h.colorbar(
    plt.cm.ScalarMappable(norm=norm, cmap=monochrome_cmap),
    cax=ax_cbar_h,
    orientation='horizontal'
)

ticks = 10.0 ** np.arange(-3, 3)

cbar_h.set_ticks(ticks)
cbar_h.set_ticklabels([
    r'$10^{-3}$',
    r'$10^{-2}$',
    r'$10^{-1}$',
    r'$10^{0}$',
    r'$10^{1}$',
    r'$10^{2}$'
])

cbar_h.set_label(r'$K_Y/X_T$', fontsize=15)

# fig_cbar_h.savefig(
#     f'{export_dir}/K_Y_colorbar_horizontal.png',
#     dpi=300, bbox_inches='tight'
# )


#%% FIGURA CON BARRA DE COLOR VERTICAL

fig_cbar_v, ax_cbar_v = plt.subplots(figsize=(0.5, 5))

cbar_v = fig_cbar_v.colorbar(
    plt.cm.ScalarMappable(norm=norm, cmap=monochrome_cmap),
    cax=ax_cbar_v,
    orientation='vertical'
)

cbar_v.set_ticks(ticks)
cbar_v.set_ticklabels([
    r'$10^{-3}$',
    r'$10^{-2}$',
    r'$10^{-1}$',
    r'$10^{0}$',
    r'$10^{1}$',
    r'$10^{2}$'
])

cbar_v.set_label(r'$K_Y/X_T$', fontsize=15)

# fig_cbar_v.savefig(
#     f'{export_dir}/K_Y_colorbar_vertical.png',
#     dpi=300, bbox_inches='tight'
# )

plt.show()