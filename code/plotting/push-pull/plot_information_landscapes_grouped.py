#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Nov 25 02:21:26 2026

@author: david
"""

#%%

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.ticker import MaxNLocator


#%% DIRECTORIOS PARA IMPORTAR Y EXPORTAR

# Directorio del proyecto
PROJECT_DIR = Path(
    '/home/david/Documentos/Doctorado/Proyecto investigación/Proyecto'
)

# Subdirectorios del proyecto
DATA_DIR = PROJECT_DIR / 'data'
FIGURES_DIR = PROJECT_DIR / 'figures'

# Directorio de datos
DATA_DIR_MI = DATA_DIR / 'push-pull' / 'information_landscapes'

# Directorio para exportar figuras
EXPORT_DIR_FIGURES = FIGURES_DIR / 'push-pull'
EXPORT_DIR_FIGURES.mkdir(parents=True, exist_ok=True)


#%% CARGAR ARCHIVOS DE DATOS

df = pd.read_csv(
    DATA_DIR_MI / 'information_landscape_metrics.csv'
)


#%% IMPORTAR VARIABLES

# Columnas
linearity_col = 'linearity_R2'
range_col = 'range_relative'
noise_col = 'noise'
mi_col = 'mutual_information_bits'


#%% CONFIGURACIÓN DE LOS GRUPOS DE INFORMACIÓN MUTUA

MI_TARGETS = [1.5, 2.5, 3.0, 3.5, 4.0]
MI_TOL = 0.1

# Límites comunes para los ejes
x_min = df[linearity_col].min()
x_max = df[linearity_col].max()

y_min = df[range_col].min()
y_max = df[range_col].max()

# Escala de color común para todos los paneles
noise_norm = Normalize(
    vmin=df[noise_col].min(),
    vmax=df[noise_col].max()
)

cmap = 'magma'


#%% GRAFICAR GRUPOS DE INFORMACIÓN MUTUA

fig, axes = plt.subplots(
    2, 3,
    figsize=(12, 7.5),
    sharex=True,
    sharey=True
)

axes = axes.flatten()

for i, target in enumerate(MI_TARGETS):

    ax = axes[i]

    # Seleccionar configuraciones dentro del grupo de información mutua
    group = df[
        (df[mi_col] >= target - MI_TOL) &
        (df[mi_col] <= target + MI_TOL)
    ]

    # Configuraciones fuera del grupo
    other = df.loc[~df.index.isin(group.index)]

    # Fondo: resto de las configuraciones
    ax.scatter(
        other[linearity_col],
        other[range_col],
        color='lightgray',
        s=18,
        alpha=0.35,
        edgecolors='none',
        zorder=1
    )

    # Configuraciones pertenecientes al grupo
    ax.scatter(
        group[linearity_col],
        group[range_col],
        c=group[noise_col],
        cmap=cmap,
        norm=noise_norm,
        s=35,
        alpha=0.9,
        edgecolors='black',
        linewidths=0.25,
        zorder=2
    )

    ax.set_title(
        rf'$I(S;Y) \approx {target:.1f}$ bits'
        f'\n(n = {len(group)})',
        fontsize=11
    )

    ax.set_xlim(x_min - 0.02, x_max + 0.02)
    ax.set_ylim(y_min - 0.03, y_max + 0.03)

    ax.grid(
        True,
        linestyle=':',
        alpha=0.35
    )


# Eliminar el sexto panel
axes[5].axis('off')

# Etiquetas compartidas
fig.supxlabel('Linearity ($R^2$)', fontsize=12)
fig.supylabel('Relative response range', fontsize=12)

# Barra de color compartida
sm = ScalarMappable(
    norm=noise_norm,
    cmap=cmap
)

sm.set_array([])

cbar = fig.colorbar(
    sm,
    ax=axes[:5],
    fraction=0.035,
    pad=0.06
)

cbar.set_label(
    'Average Fano factor',
    fontsize=11
)

# Ajustes finales
fig.subplots_adjust(
    left=0.09,
    right=0.84,
    bottom=0.10,
    top=0.92,
    wspace=0.15,
    hspace=0.28
)

# Guardar figura
fig.savefig(
    EXPORT_DIR_FIGURES / 'MI_groups_linearity_range_noise.pdf',
    format='pdf',
    bbox_inches='tight'
)

plt.show()
plt.close(fig)


#%% SELECCIONAR CONFIGURACIONES CON INFORMACIÓN MUTUA DE 3.5 BITS

MI_TARGET = 3.5
MI_TOL = 0.1

group = df[
    (df[mi_col] >= MI_TARGET - MI_TOL) &
    (df[mi_col] <= MI_TARGET + MI_TOL)
].copy()

print(f'MI target: {MI_TARGET} bits')
print(f'Number of configurations: {len(group)}')


#%% GRAFICAR CONFIGURACIONES CON INFORMACIÓN MUTUA DE 3.5 BITS

def make_scatter(
    x,
    y,
    color,
    xlabel,
    ylabel,
    colorbar_label,
    cmap,
    filename
):

    fig = plt.figure(figsize=(8, 8))

    # Eje principal
    ax = fig.add_axes([0.13, 0.19, 0.78, 0.72])

    norm = Normalize(
        vmin=group[color].min(),
        vmax=group[color].max()
    )

    sc = ax.scatter(
        group[x],
        group[y],
        c=group[color],
        cmap=cmap,
        norm=norm,
        s=100,
        edgecolors='black',
        linewidths=0.3
    )

    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)

    ax.set_box_aspect(1)

    ax.grid(
        True,
        linestyle=':',
        alpha=0.35
    )

    # Barra de color horizontal
    cax = fig.add_axes([0.13, 0.09, 0.78, 0.035])

    cbar = fig.colorbar(
        sc,
        cax=cax,
        orientation='horizontal'
    )
    
    cbar.locator = MaxNLocator(nbins=5)
    cbar.update_ticks()

    cbar.set_label(
        colorbar_label,
        labelpad=6
    )

    # Guardar figura
    # fig.savefig(
    #     EXPORT_DIR_FIGURES / f'{filename}.pdf',
    #     format='pdf',
    #     bbox_inches='tight',
    #     dpi=300
    # )

    # plt.show()
    # plt.close(fig)


# LINEALIDAD VS. RANGO
# Color: ruido

make_scatter(
    x=linearity_col,
    y=range_col,
    color=noise_col,
    xlabel='Linearity ($R^2$)',
    ylabel='Relative response range',
    colorbar_label='Average Fano factor',
    cmap='magma',
    filename='linearity_vs_range_grouped_by_information'
)


# LINEALIDAD VS. RUIDO
# Color: rango

make_scatter(
    x=linearity_col,
    y=noise_col,
    color=range_col,
    xlabel='Linearity ($R^2$)',
    ylabel='Average Fano factor',
    colorbar_label='Relative response range',
    cmap='cividis',
    filename='linearity_vs_noise_grouped_by_information'
)


# RANGO VS. RUIDO
# Color: linealidad

make_scatter(
    x=range_col,
    y=noise_col,
    color=linearity_col,
    xlabel='Relative response range',
    ylabel='Average Fano factor',
    colorbar_label='Linearity ($R^2$)',
    cmap='inferno',
    filename='range_vs_noise_grouped_by_information'
)