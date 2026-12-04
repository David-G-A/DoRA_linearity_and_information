#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Nov 24 23:34:38 2026

@author: david
"""

#%%

import sys
from pathlib import Path

PROJECT_DIR = Path(
    '/home/david/Documentos/Doctorado/Proyecto investigación/Proyecto'
)

# Subdirectorios del proyecto
SCRIPTS_DIR = PROJECT_DIR / 'scripts'
DATA_DIR = PROJECT_DIR / 'data'
FIGURES_DIR = PROJECT_DIR / 'figures'

# Agregar el directorio de scripts a Python
sys.path.append(str(SCRIPTS_DIR))

# Importar funciones del proyecto
import functions.distributions as distr
import functions.information as info
import functions.dose_response as dr

# Librerías de Python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable


#%% DIRECTORIOS PARA IMPORTAR Y EXPORTAR

# Directorio de datos
DATA_DIR_ABR = DATA_DIR / 'push-pull' / 'dimensionless_abr_initial'

# Directorio para exportar figuras
EXPORT_DIR_FIGURES = FIGURES_DIR / 'push-pull'
EXPORT_DIR_FIGURES.mkdir(parents=True, exist_ok=True)

# Directorio para exportar datos
EXPORT_DIR_DATA = DATA_DIR / 'push-pull' / 'information_landscapes'
EXPORT_DIR_DATA.mkdir(parents=True, exist_ok=True)


#%% CARGAR ARCHIVOS DE DATOS

params = np.load(DATA_DIR_ABR / 'params.npz')

dr_curves_data = np.load(DATA_DIR_ABR / 'dose_response_curves.npz')

stoch_data = np.load(
    DATA_DIR_ABR / 'stochastic.npz',
    allow_pickle=True
)


#%% IMPORTAR VARIABLES

# Parámetros
VOL = params['VOL'].item()
AVOG = params['AVOG'].item()

X_tot = params['X_tot'].item()
Y_tot = params['Y_tot'].item()

a_vals = params['a_vals']
b_vals = params['b_vals']
r_vals = params['r_vals']

# Curvas dosis-respuesta
S_vals = dr_curves_data['S_vals']
Xa_curve = dr_curves_data['Xa_curve']
Ya_curves = dr_curves_data['Ya_curves']

# Simulaciones estocásticas
signal_space = stoch_data['signal_space']
num_signals = len(signal_space)
P_Ya_given_S = stoch_data['P_Ya_given_S']


#%% PREPARAR VARIABLES PARA EL ANÁLISIS

# Ocupación del receptor en el espacio de señales
# Se hace una interpolación porque tenemos dos intervalos de señal.
# S_vals: con el que calculamos las curvas dosis-respuesta deterministas
# signal_space: para las simulaciones estocásticas.
Xa_at_signals = np.interp(
    signal_space,
    S_vals,
    Xa_curve
)

occupancy = Xa_at_signals / X_tot

# Distribución uniforme de señales
P_S = {q: 1 / num_signals for q in range(num_signals)}


#%% CALCULAR MÉTRICAS

results = []

for i, a in enumerate(a_vals):
    for j, b in enumerate(b_vals):
        for m, r in enumerate(r_vals):

            # Distribuciones estocásticas para cada señal
            distributions = list(P_Ya_given_S[i, j, m])

            # Linealidad
            response_curve = np.interp(
                signal_space,
                S_vals,
                Ya_curves[i, j, m]
            )

            response_norm = response_curve / Y_tot

            linearity = dr.linearity_metric(
                occupancy,
                response_norm
            )

            # Rango de respuesta
            response_range = distr.response_range_from_distributions(
                distributions,
                range_type='relative',
                Y_tot=Y_tot * VOL * AVOG
            )

            # Ruido
            noise = distr.average_fano_from_distributions(
                distributions
            )

            # Información mutua
            P_SR = info.joint_probability(
                P_S,
                distributions
            )

            P_R = info.marginalize_response(P_SR)

            mutual_information = info.mutual_information(
                P_S,
                P_R,
                P_SR
            )

            # Guardar resultados
            results.append({
                'a': float(a),
                'b': float(b),
                'r': float(r),
                'linearity_R2': float(linearity),
                'range_relative': float(response_range),
                'noise': float(noise),
                'mutual_information_bits': float(mutual_information)
            })


#%% GUARDAR RESULTADOS

results = pd.DataFrame(results)

results.to_csv(
    EXPORT_DIR_DATA / 'information_landscape_metrics.csv',
    index=False
)

print('\nResumen de resultados:')
print(results.describe().T)


#%% GRAFICAR PAISAJES DE INFORMACIÓN

# Escala común de información mutua
mi_values = results['mutual_information_bits'].to_numpy()
mi_values = mi_values[np.isfinite(mi_values)]

mi_norm = Normalize(
    vmin=mi_values.min(),
    vmax=mi_values.max()
)

cmap = 'viridis'


# Función para graficar los paisajes
def plot_information_landscape(
    x,
    y,
    x_label,
    y_label,
    filename,
    title
):

    fig, ax = plt.subplots(figsize=(8, 8))

    ax.scatter(
        x,
        y,
        c=results['mutual_information_bits'],
        cmap=cmap,
        norm=mi_norm,
        s=100,
        alpha=0.7,
        edgecolors='none'
    )

    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    ax.set_title(title)

    ax.set_box_aspect(1)
    ax.grid(True, alpha=0.25)

    fig.tight_layout()

    fig.savefig(
        EXPORT_DIR_FIGURES / f'{filename}.pdf',
        format='pdf',
        bbox_inches='tight',
        dpi=300
    )

    plt.show()
    plt.close(fig)


# PAISAJE 1: LINEALIDAD Y RANGO

plot_information_landscape(
    x=results['linearity_R2'],
    y=results['range_relative'],
    x_label='Linearity (R²)',
    y_label='Relative response range',
    filename='landscape_linearity_range_MI',
    title='Linearity and response range'
)


# PAISAJE 2: LINEALIDAD Y RUIDO

plot_information_landscape(
    x=results['linearity_R2'],
    y=results['noise'],
    x_label='Linearity (R²)',
    y_label='Average Fano factor',
    filename='landscape_linearity_noise_MI',
    title='Linearity and noise'
)


# PAISAJE 3: RANGO Y RUIDO

plot_information_landscape(
    x=results['range_relative'],
    y=results['noise'],
    x_label='Relative response range',
    y_label='Average Fano factor',
    filename='landscape_range_noise_MI',
    title='Response range and noise'
)


#%% BARRA DE COLOR

fig, ax = plt.subplots(figsize=(8, 2))

sm = ScalarMappable(norm=mi_norm, cmap=cmap)
sm.set_array([])

colorbar = fig.colorbar(
    sm,
    ax=ax,
    orientation='horizontal'
)

colorbar.set_label('Mutual information (bits)')

ax.remove()

fig.tight_layout()

# fig.savefig(
#     EXPORT_DIR_FIGURES / 'colorbar_mutual_information.pdf',
#     format='pdf',
#     bbox_inches='tight',
#     dpi=300
# )

plt.show()
plt.close(fig)