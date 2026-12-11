#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Aug 29 18:47:07 2026

@author: david
"""

#%%

"""
En este script se importan los datos generados de las simulaciones del mecanismo Push-Pull tomando las tasas k3 y k4 iguales a cero y variando las tasas k5 y k6. La intención es mostrar cómo la linealidad es máxima cuando k5 = k6 y disminuye en medida que ambas tasas se difieren. En este caso medimos la linealidad a través de la métrica de DoRA, ya que, para el mecanismo Push-Pull con k3 = k4 = 0, el máximo de la respuesta está determinado por la concentración total de Y, de modo que Ymax = Ytot. Por lo tanto, la normalización de la respuesta respecto a su valor máximo observado es equivalente a la normalización respecto a Ytot, y DoRA puede utilizarse directamente como una medida de la linealidad entre las respuestas normalizadas de X* y Y*. Se muestra un heatmap en donde la máxima linealidad (Dora = 1) aparece en la identidad de la matriz.

Pregunta: ¿Qué ocurre con la linealidad cuando modifico el balance entre k5 y k6, manteniendo el rango completo?
"""

#%%

import sys

PROJECT_DIR = (
    '/home/david/Documentos/Doctorado/Proyecto investigación/Proyecto'
)
SCRIPTS_DIR = f'{PROJECT_DIR}/scripts'

sys.path.append(SCRIPTS_DIR)
import functions.distributions as distr
import functions.information as info
import functions.stochastic as stoch
import functions.dose_response as dr

# Python libraries
import numpy as np
import matplotlib.pyplot as plt
# import matplotlib.gridspec as gridspec
# import matplotlib.colors as mcolors
# import matplotlib.cm as cm
# from collections import defaultdict


#%% DIRECTORIOS PARA IMPORTAR Y EXPORTAR

# Directorio para importar datos
DATA_DIR = f'{PROJECT_DIR}/data/push-pull'

# Directorio para exportar figuras
EXPORT_DIR = f'{PROJECT_DIR}/figures/push-pull'


#%% CARGAR ARCHIVO DE DATOS

params = np.load(
    f'{DATA_DIR}/k3k4_zero_vary_k5k6/params.npz'
)

dr_curves_data = np.load(
    f'{DATA_DIR}/k3k4_zero_vary_k5k6/dose_response_curves.npz'
)

stoch_data = np.load(
    f'{DATA_DIR}/k3k4_zero_vary_k5k6/stochastic.npz',
    allow_pickle=True
)


#%% IMPORTAR VARIABLES

# Parámetros
VOL = params['VOL']
X_tot = params['X_tot']
Y_tot = params['Y_tot']

# Curvas dr
k5_vals = dr_curves_data['k5_vals']
k6_vals = dr_curves_data['k6_vals']
S_vals = dr_curves_data['S_vals']
Xa_curve = dr_curves_data['Xa_curve']
Ya_curves = dr_curves_data['Ya_curves']
metadata = dr_curves_data['metadata']

# Simulaciones estocásticas
signal_space = stoch_data['signal_space']
num_signals = stoch_data['num_signals']
P_Ya_given_S = stoch_data['P_Ya_given_S']


#%% NORMALIZACIÓN DE CURVAS DOSIS-RESPUESTA

#--- Receptor ---
Xa_obs = Xa_curve
Xa_curve_norm = dr.normalize_curve(
    Xa_obs,
    scheme="total_range",
    total=X_tot
)

#--- Respuesta ---
Ya_obs = np.asarray(Ya_curves)

Ya_curves_norm_range = np.empty_like(Ya_obs, dtype=float)
Ya_curves_norm_tot = np.empty_like(Ya_obs, dtype=float)

for i in range(Ya_obs.shape[0]):
    for j in range(Ya_obs.shape[1]):

        curve = Ya_obs[i, j, :]

        # Norm. por rango efectivo
        Ya_curves_norm_range[i, j, :] = dr.normalize_curve(
            curve,
            scheme="effective_range"
        )

        # Norm. por proteína total
        Ya_curves_norm_tot[i, j, :] = dr.normalize_curve(
            curve,
            scheme="total_range",
            total=Y_tot
        )


#%% MOSTRAR CURVAS DE DOSIS-RESPUESTA NORMALIZADAS

for i, k5 in enumerate(k5_vals):
    for j, k6 in enumerate(k6_vals):
        plt.semilogx(S_vals, Ya_curves_norm_tot[i, j])
plt.title('Dose-response curves\n'
          '(total protein normalization)')
plt.xlabel('Dose (Signal)')
plt.ylabel('Response')
plt.show()


for i, k5 in enumerate(k5_vals):
    for j, k6 in enumerate(k6_vals):
        plt.semilogx(S_vals, Ya_curves_norm_range[i, j])
plt.title('Dose-response curves\n'
          '(effective response normalization)')
plt.xlabel('Dose (Signal)')
plt.ylabel('Response')
plt.show()


#%% MOSTRAR Y* vs X*¨

for i, k5 in enumerate(k5_vals):
    for j, k6 in enumerate(k6_vals):
        plt.plot(Xa_curve_norm, Ya_curves_norm_tot[i, j])
plt.title('Response vs occupancy\n'
          '(total protein normalization)')
plt.xlabel('Occupancy')
plt.ylabel('Response')
plt.show()


for i, k5 in enumerate(k5_vals):
    for j, k6 in enumerate(k6_vals):
        plt.plot(Xa_curve_norm, Ya_curves_norm_range[i, j])
plt.title('Response vs occupancy\n'
          '(effective response normalization)')
plt.xlabel('Occupancy')
plt.ylabel('Response')
plt.show()


#%% MATRIZ DE DoRA DETERMINISTA

# DoRA norm por rango efectivo
dora_matrix_range = np.zeros((len(k5_vals), len(k6_vals)))
# DoRA norm por proteína total
dora_matrix_tot = np.zeros((len(k5_vals), len(k6_vals)))

for i, k5 in enumerate(k5_vals):
    for j, k6 in enumerate(k6_vals):
        dora_range = dr.DoRA_metric(
            Ya_curves_norm_range[i, j], Xa_curve_norm
        )
        dora_tot = dr.DoRA_metric(
            Ya_curves_norm_tot[i, j], Xa_curve_norm
        )
        dora_matrix_range[i, j] = dora_range
        dora_matrix_tot[i, j] = dora_tot


#%% MATRIZ DE RANGOS (DETERMINISTA)

# range_matrix_det = np.zeros((len(k5_vals), len(k6_vals)))

# for i, k5 in enumerate(k5_vals):
#     for j, k6 in enumerate(k6_vals):
#         min_plateau = min(Ya_curves[i, j])
#         max_plateau = max(Ya_curves[i, j])
#         range_matrix_det[i, j] = abs(max_plateau - min_plateau)


#%% MATRICES DE INFO, RANGO Y RUIDO

# Convertimos signal space a partículas
ssp = stoch.convert_to_particles(signal_space, VOL)

# Definimos las matrices
info_matrix = np.zeros((len(k5_vals), len(k6_vals)))
range_matrix = np.zeros((len(k5_vals), len(k6_vals)))
noise_matrix = np.zeros((len(k5_vals), len(k6_vals)))

# Iteramos sobre cada parámetro
for i, k5 in enumerate(k5_vals):
    for j, k6 in enumerate(k6_vals):

        # Distribuciones para cada par (k3, k4)
        distributions = P_Ya_given_S[i, j]

        # P(S)
        P_S = {s: 1 / num_signals for s in ssp}
        # P(S,R) a partir de P(S) y P(R|S)
        P_SR = info.joint_probability(P_S, P_Ya_given_S[i, j])
        # P(R) a partir de P(S,R)
        P_R = info.marginalize_response(P_SR)

        # Información mutua
        info_matrix[i, j] = (
            info.mutual_information(P_S, P_R, P_SR)
        )

        # Rango de resp
        range_matrix[i, j] = (
            distr.response_range_from_distributions(
                distributions,
                Y_tot=stoch.convert_to_particles(Y_tot, VOL),
                range_type='relative')
        )

        # Ruido
        noise_matrix[i, j] = (
            distr.average_fano_from_distributions(distributions)
        )


#%% DEFINIR BORDES DE CUADRÍCULA PARA HEATMAP

# Esta parte es para definir los bordes de la cuadrícula.
# Al ser valores en escala logarítmica, usamos la media
# geométrica para calcular los bordes.
k5_edges = np.concatenate([
    [k5_vals[0] / np.sqrt(k5_vals[1] / k5_vals[0])],
    np.sqrt(k5_vals[:-1] * k5_vals[1:]),
    [k5_vals[-1] * np.sqrt(k5_vals[-1] / k5_vals[-2])]
])

k6_edges = np.concatenate([
    [k6_vals[0] / np.sqrt(k6_vals[1] / k6_vals[0])],
    np.sqrt(k6_vals[:-1] * k6_vals[1:]),
    [k6_vals[-1] * np.sqrt(k6_vals[-1] / k6_vals[-2])]
])


#%% GRAFICAR HEATMAP DoRA

cmap_dora = 'plasma'

# Por rango efectivo
fig, ax = plt.subplots(figsize=(7, 6))

mesh = ax.pcolormesh(
    k5_edges,
    k6_edges,
    dora_matrix_range,
    shading='flat',
    cmap = cmap_dora,
    vmin=0,
    vmax=1
)

ax.set_xscale('log')
ax.set_yscale('log')

ax.set_ylabel(r'$k_5$', fontsize=15)
ax.set_xlabel(r'$k_6$', fontsize=15)

ax.set_title('DoRA by effective-range normalization', fontsize=15)

fig.colorbar(mesh, ax=ax, label='Value')

fig.savefig(
    f"{EXPORT_DIR}/heatmap_k3k4_zero_vary_k5k6_dora_range.pdf",
    format="pdf",
    bbox_inches="tight",  # recorta espacios en blanco
    dpi=300
)

plt.show()


# Por proteína total
fig, ax = plt.subplots(figsize=(7, 6))

mesh = ax.pcolormesh(
    k5_edges,
    k6_edges,
    dora_matrix_tot,
    shading='flat',
    cmap = cmap_dora,
    vmin=0,
    vmax=1
)

ax.set_xscale('log')
ax.set_yscale('log')

ax.set_ylabel(r'$k_5$', fontsize=15)
ax.set_xlabel(r'$k_6$', fontsize=15)

ax.set_title('DoRA by total-protein normalization', fontsize=15)

fig.colorbar(mesh, ax=ax, label='Value')

fig.savefig(
    f"{EXPORT_DIR}/heatmap_k3k4_zero_vary_k5k6_dora_tot.pdf",
    format="pdf",
    bbox_inches="tight",  # recorta espacios en blanco
    dpi=300
)

plt.show()


#%% GRAFICAR HEATMAP DE INFORMACIÓN

cmap_info = 'viridis'

fig, ax = plt.subplots(figsize=(7, 6))

mesh = ax.pcolormesh(
    k5_edges,
    k6_edges,
    info_matrix/np.max(info_matrix),
    shading='flat',
    cmap=cmap_info,
    vmin=0,
    vmax=1
)

ax.set_xscale('log')
ax.set_yscale('log')

ax.set_ylabel(r'$k_5$', fontsize=15)
ax.set_xlabel(r'$k_6$', fontsize=15)

ax.set_title('Mutual information', fontsize=15)

fig.colorbar(mesh, ax=ax, label='Normalized value')

fig.savefig(
    f"{EXPORT_DIR}/heatmap_k3k4_zero_vary_k5k6_information.pdf",
    format="pdf",
    bbox_inches="tight",  # recorta espacios en blanco
    dpi=300
)

plt.show()


#%% GRAFICAR HEATMAP DE RANGOS

cmap_range = 'Blues'

fig, ax = plt.subplots(figsize=(7, 6))

mesh = ax.pcolormesh(
    k5_edges,
    k6_edges,
    range_matrix,
    shading='flat',
    cmap=cmap_range,
    vmin=0,
    vmax=1
)

ax.set_xscale('log')
ax.set_yscale('log')

ax.set_ylabel(r'$k_5$', fontsize=15)
ax.set_xlabel(r'$k_6$', fontsize=15)

ax.set_title('Range', fontsize=15)

fig.colorbar(mesh, ax=ax, label='Normalized value')

# fig.savefig(
#     f"{EXPORT_DIR}/heatmap_k3k4_zero_vary_k5k6_range.pdf",
#     format="pdf",
#     bbox_inches="tight",  # recorta espacios en blanco
#     dpi=300
# )

plt.show()


#%% GRAFICAR HEATMAP DE RUIDO

cmap_noise = 'BuPu'

fig, ax = plt.subplots(figsize=(7, 6))

mesh = ax.pcolormesh(
    k5_edges,
    k6_edges,
    noise_matrix/np.max(noise_matrix),
    shading='flat',
    cmap=cmap_noise,
    vmin=0,
    vmax=1
)

ax.set_xscale('log')
ax.set_yscale('log')

ax.set_ylabel(r'$k_5$', fontsize=15)
ax.set_xlabel(r'$k_6$', fontsize=15)

ax.set_title('Noise', fontsize=15)

fig.colorbar(mesh, ax=ax, label='Normalized value')

# fig.savefig(
#     f"{EXPORT_DIR}/heatmap_k3k4_zero_vary_k5k6_noise.pdf",
#     format="pdf",
#     bbox_inches="tight",  # recorta espacios en blanco
#     dpi=300
# )

plt.show()


#%%

### PARTE DE LINEALIDAD Y PAISAJE (PRUEBAS)


#%% MATRICES DE LINEALIDAD

linearity_matrix_range = np.zeros(
    (len(k5_vals), len(k6_vals))
)

linearity_matrix_tot = np.zeros(
    (len(k5_vals), len(k6_vals))
)

for i, k5 in enumerate(k5_vals):
    for j, k6 in enumerate(k6_vals):

        # Coordenada X: ocupación normalizada
        x = Xa_curve_norm

        # ---------------------------------
        # Normalización por rango efectivo
        # ---------------------------------
        y = Ya_curves_norm_range[i, j]

        linearity_matrix_range[i, j] = dr.linearity_metric(
            x, y
        )

        # ---------------------------------
        # Normalización por Y_tot
        # ---------------------------------
        y = Ya_curves_norm_tot[i, j]

        linearity_matrix_tot[i, j] = dr.linearity_metric(
            x, y
        )


#%% HEATMAP DE LINEALIDAD — RANGO EFECTIVO

cmap_lineality = 'Reds'

fig, ax = plt.subplots(figsize=(7, 6))

mesh = ax.pcolormesh(
    k5_edges,
    k6_edges,
    linearity_matrix_range,
    shading='flat',
    cmap=cmap_lineality,
    # vmin=0,
    vmax=1
)

ax.set_xscale('log')
ax.set_yscale('log')

ax.set_ylabel(r'$k_5$', fontsize=15)
ax.set_xlabel(r'$k_6$', fontsize=15)

ax.set_title(
    'Linearity ($R^2$)\n'
    'effective-range normalization',
    fontsize=15
)

fig.colorbar(
    mesh,
    ax=ax,
    label=r'Linearity ($R^2$)'
)

# fig.savefig(
#     f"{EXPORT_DIR}/heatmap_k3k4_zero_vary_k5k6_linearity_range.pdf",
#     format='pdf',
#     bbox_inches='tight',
#     dpi=300
# )

plt.show()

#%% HEATMAP DE LINEALIDAD — Y_tot

fig, ax = plt.subplots(figsize=(7, 6))

mesh = ax.pcolormesh(
    k5_edges,
    k6_edges,
    linearity_matrix_tot,
    shading='flat',
    cmap=cmap_lineality,
    # vmin=0,
    vmax=1
)

ax.set_xscale('log')
ax.set_yscale('log')

ax.set_ylabel(r'$k_5$', fontsize=15)
ax.set_xlabel(r'$k_6$', fontsize=15)

ax.set_title(
    'Linearity ($R^2$)\n'
    'total-protein normalization',
    fontsize=15
)

fig.colorbar(
    mesh,
    ax=ax,
    label=r'Linearity ($R^2$)'
)

# fig.savefig(
#     f"{EXPORT_DIR}/heatmap_k3k4_zero_vary_k5k6_linearity_tot.pdf",
#     format='pdf',
#     bbox_inches='tight',
#     dpi=300
# )

plt.show()


#%% CONVERTIR MATRICES EN DATOS LINEALES

# Elegir qué versión de DoRA usar como medida de linealidad
# dora_matrix = dora_matrix_range
# dora_matrix = dora_matrix_tot


# Normalización de información y ruido
# info_norm = info_matrix / np.max(info_matrix)
# noise_norm = noise_matrix / np.max(noise_matrix)


# Crear una fila por cada combinación (k5, k6)
data = []

for i, k5 in enumerate(k5_vals):
    for j, k6 in enumerate(k6_vals):

        data.append({
            'k5': k5,
            'k6': k6,
            'range': range_matrix[i, j],
            'linearity': linearity_matrix_tot[i, j],
            'dora': dora_matrix_tot[i, j],
            'noise': noise_matrix[i, j],
            'information': info_matrix[i, j]
        })


# Convertir a array estructurado de NumPy
data = np.array([
    (
        row['k5'],
        row['k6'],
        row['range'],
        row['linearity'],
        row['dora'],
        row['noise'],
        row['information']
    )
    for row in data
], dtype=[
    ('k5', float),
    ('k6', float),
    ('range', float),
    ('linearity', float),
    ('dora', float),
    ('noise', float),
    ('information', float)
])


#%% ESPACIO RANGO-LINEALIDAD-RUIDO
# El color representa información

fig = plt.figure(figsize=(9, 7))
ax = fig.add_subplot(111, projection='3d')

sc = ax.scatter(
    data['range'],
    data['linearity'],
    data['noise'],
    c=data['information'],
    cmap='viridis',
    s=50,
    # vmin=np.min(info_matrix),
    # vmax=np.max(info_matrix)
)

ax.set_xlabel('Range')
ax.set_ylabel('Linearity')
ax.set_zlabel('Noise')

ax.set_title('Range–linearity–noise space')

cbar = fig.colorbar(sc, ax=ax, pad=0.1)
cbar.set_label('Mutual information')

plt.show()

#%% ESPACIO RANGO-LINEALIDAD-RUIDO
# El color representa información

fig = plt.figure(figsize=(9, 7))
ax = fig.add_subplot(111, projection='3d')

sc = ax.scatter(
    data['range'],
    data['dora'],
    data['noise'],
    c=data['information'],
    cmap='viridis',
    s=50,
    # vmin=np.min(info_matrix),
    # vmax=np.max(info_matrix)
)

ax.set_xlabel('Range')
ax.set_ylabel('DoRA')
ax.set_zlabel('Noise')

ax.set_title('Range–dora–noise space')

cbar = fig.colorbar(sc, ax=ax, pad=0.1)
cbar.set_label('Mutual information')

plt.show()

#%% ESPACIO LINEARIDAD-DoRA-INFO
# El color representa información

fig = plt.figure(figsize=(9, 7))
ax = fig.add_subplot(111, projection='3d')

sc = ax.scatter(
    data['linearity'],
    data['dora'],
    data['information'],
    c=data['noise'],
    cmap='viridis',
    s=50,
    # vmin=np.min(info_matrix),
    # vmax=np.max(info_matrix)
)

ax.set_xlabel('linearity')
ax.set_ylabel('DoRA')
ax.set_zlabel('information')

ax.set_title('Linearity–dora–information space')

cbar = fig.colorbar(sc, ax=ax, pad=0.1)
cbar.set_label('Noise')

plt.show()
