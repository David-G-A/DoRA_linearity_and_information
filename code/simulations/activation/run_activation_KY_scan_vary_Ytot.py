#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr 29 15:14:32 2026

@author: david
"""

#%%

import numpy as np
import random
import sys
from pathlib import Path

PROJECT_DIR = (
    '/home/david/Documentos/Doctorado/Proyecto investigación/Proyecto'
)

SCRIPTS_DIR = f'{PROJECT_DIR}/scripts'
sys.path.append(SCRIPTS_DIR)

from models.model_stochastic import model_stoch
import functions.dose_response as dr

np.random.seed(42)
random.seed(42)


#%% 1) PARÁMETROS GLOBALES

# Volumen de la célula
VOL = 167e-15
AVOG = 6.02e23

# Concentraciones totales
X_tot = 1e-8
Y_tot = 1e-7 # Variar 1e-6, 1e-7, 1e-8


#%% 2) PARÁMETROS MECANISMO ACTIVACIÓN

# Parámetros cinéticos del receptor (centrado en K_X = 1e-7)
k1 = 1
k2 = 1e-7

# Parámetros cinéticos de la respuesta
k3 = 0 # Activación basal
k4 = 1 # Desactivación basal
k6 = 0 # Activación mediada por X

# Parámetro de desrepresión
# K_Y = k4 / k5
# Por tanto, k5 = k4 / K_Y


#%% 3) INTERVALOS DE SEÑAL Y K_Y

# Constante de disociación del receptor
K_X = k2 / k1

# Intervalo de señal para las curvas dosis-respuesta
S_vals = np.logspace(
    np.log10(K_X) - 3,
    np.log10(K_X) + 3,
    100
)

# Variamos K_Y
num_K_Y_vals = 100
K_Y_vals = np.logspace(-4, 3, num=num_K_Y_vals) * X_tot

# Constantes k5 correspondientes a cada K_Y
k5_vals = k4 / K_Y_vals


#%% 4) DIRECTORIOS PARA GUARDAR RESULTADOS

DATA_DIR = Path(f'{PROJECT_DIR}/data/activation/vary_Ytot')

def format_sci(x):
    return f'{x:.0e}'.replace('e-0', 'e-').replace('e+0', 'e+')

Ytot_str = format_sci(Y_tot)

OUTPUT_DIR = DATA_DIR / f'Ytot_{Ytot_str}'
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


#%% 5) EXPORTAR PARÁMETROS

metadata_params = '''Parámetros de la simulación

Parámetros globales:
- VOL: volumen del sistema.
- AVOG: número de Avogadro.
- X_tot, Y_tot: concentraciones totales.

Constantes cinéticas:
- k1: tasa de asociación receptor-estímulo.
- k2: tasa de disociación receptor-estímulo.
- k3: tasa de activación basal de Y.
- k4: tasa de desactivación basal de Y*.
- k5_vals: valores de k5 calculados a partir de K_Y según la relación K_Y = k4/k5.
- k6: tasa de desactivación de Y*.

Ejes del sistema:
K_Y_vals: barrido del parámetro K_Y.
S_vals: valores de la señal (para curvas dosis-respuesta).

Notas:
- Se utiliza el mecanismo de desrepresión (k3 = k6 = 0).
'''

# Exportar datos parámetros
np.savez(
    OUTPUT_DIR / 'params.npz',
    VOL=VOL,
    AVOG=AVOG,
    X_tot=X_tot,
    Y_tot=Y_tot,
    k1=k1,
    k2=k2,
    k3=k3,
    k4=k4,
    k5_vals=k5_vals,
    k6=k6,
    S_vals=S_vals,
    K_Y_vals=K_Y_vals,
    metadata=metadata_params
)


#%% 6) OBTENCIÓN DE CURVAS DOSIS-RESPUESTA DETERMINISTAS

#--- Receptor ---

Xa_curve = (k1*X_tot*S_vals) / (k2 + k1*S_vals)

#--- Respuesta ---

Ya_curves = np.empty(
    (len(K_Y_vals), len(Xa_curve))
)

for i, K_Y in enumerate(K_Y_vals):

    k5 = k5_vals[i]

    Ya_curves[i, :] = (
        ((k3 + k5*Xa_curve) * Y_tot)
        / (k3 + k4 + k6*X_tot + (k5 - k6)*Xa_curve)
    )


#%% 7) EXPORTAR CURVAS DOSIS-RESPUESTA

metadata_dose_response ='''Curvas de dosis-respuesta

Estructura:
- Xa_curve[j] corresponde a S_vals[j].
- Ya_curves[i,j] corresponde a (K_Y_vals[i], S_vals[j]).

Parámetros:
- K_X: constante de disociación del receptor.
- K_Y_vals: valores del parámetro K_Y.
- X_tot, Y_tot: concentraciones totales.

Curvas del receptor:
- Xa_curve[j]: concentración estacionaria de X* en función de S.

Curvas de la respuesta:
- Ya_curves[i,j]: concentración estacionaria de Y* para
  cada combinación de K_Y y S.

Notas:
- Xa depende únicamente de S.
- Ya depende de K_Y y S.
- Las curvas corresponden al estado estacionario determinista.
'''

np.savez(
    OUTPUT_DIR / 'dose_response_curves.npz',
    X_tot=X_tot,
    Y_tot=Y_tot,
    K_X=K_X,
    K_Y_vals=K_Y_vals,
    S_vals=S_vals,
    Xa_curve=Xa_curve,
    Ya_curves=Ya_curves,
    metadata=metadata_dose_response
)


#%% 8) CONSTRUCCIÓN DEL ESPACIO DE SEÑALES

# Intervalo de señal correspondiente al 1%-99% de ocupación
a = 0
b = 100

Sa, Sb = dr.effective_doses(Xa_curve, S_vals, (a, b))

# Número de concentraciones de señal
num_signals = 61

# Espacio de señales logarítmicamente espaciado
signal_space = np.logspace(
    np.log10(Sa),
    np.log10(Sb),
    num_signals
)


#%% 9) SIMULACIONES ESTOCÁSTICAS

print(f'Parameter Y_tot: {Y_tot}\n')

# Tiempo final de simulación
final_time = 1e8

# Número máximo de reacciones de Ya por simulación
num_reactions_Ya = 50000

# Arrays para guardar resultados
reactions = np.empty(
    (len(K_Y_vals), len(signal_space)),
    dtype=object
)

distribs_Ya_given_S = np.empty(
    (len(K_Y_vals), len(signal_space)),
    dtype=object
)

# Información adicional de cada simulación
simulation_times = np.empty(
    (len(K_Y_vals), len(signal_space)),
    dtype=float
)

num_states = np.empty(
    (len(K_Y_vals), len(signal_space)),
    dtype=int
)

reaction_limit_reached = np.empty(
    (len(K_Y_vals), len(signal_space)),
    dtype=bool
)


for i, K_Y in enumerate(K_Y_vals):

    k5 = k5_vals[i]

    print(f'Num: {i}, K_Y: {K_Y}, k5: {k5}')

    # cuenta cuántas reacciones alcanzaron el límite de reacciones
    completed = 0

    for j, S in enumerate(signal_space):
        
        # Estados estacionarios (condiciones iniciales)
        Xa_ss = (k1*X_tot*S) / (k2 + k1*S)

        Ya_ss = (
            ((k3 + k5*Xa_ss) * Y_tot)
            / (k3 + k4 + k6*X_tot + (k5 - k6)*Xa_ss)
        )

        # Simulación estocástica
        simul = model_stoch(
            X_tot,
            Y_tot,
            Xa_ss,
            Ya_ss,
            S,
            k1,
            k2,
            k3,
            k4,
            k5,
            k6,
            VOL,
            final_time,
            react_num={'Ya': num_reactions_Ya},
            store_trajectory=False,
            distribution_species='Ya'
        )

        # Guardar contadores de reacciones
        reactions[i, j] = simul.reactions

        # Guardar distribución de P(Y* | S)
        distribs_Ya_given_S[i, j] = simul.state_probabilities

        # Guardar tiempo alcanzado
        simulation_times[i, j] = simul.simulation_time

        # Número de estados en la distribución
        num_states[i, j] = len(simul.state_probabilities)

        # Comprobar si se alcanzó el límite de reacciones
        reaction_limit_reached[i, j] = (
            simul.reactions['Ya'] >= num_reactions_Ya
        )

        if reaction_limit_reached[i, j]:
            completed += 1

    # Resumen del bloque de K_Y
    print(
        f'  Simulaciones completadas: '
        f'{completed}/{num_signals}'
    )

    print(
        f'  Tiempo de simulación: '
        f'mín = {simulation_times[i, :].min():.3e}, '
        f'máx = {simulation_times[i, :].max():.3e}'
    )

    print(
        f'  Reacciones de Ya: '
        f'mín = {min(r["Ya"] for r in reactions[i, :])}, '
        f'máx = {max(r["Ya"] for r in reactions[i, :])}'
    )


#%% 10) EXPORTAR DATOS DE SIMULACIONES ESTOCÁSTICAS

metadata_stochastic = '''Simulación estocástica

Estructura:
- Datos organizados según los ejes (K_Y_vals[i], signal_space[j]).

Ejes:
- K_Y_vals: {num_K_Y_vals} valores del parámetro K_Y.
- signal_space: {num_signals} concentraciones de señal.

Parámetros de simulación:
- final_time: {final_time}.
- num_reactions_Ya: {num_reactions_Ya}.
- Se utiliza el método de almacenamiento directo de distribuciones.
- No se almacenan las trayectorias completas.

Datos de la simulación:
- reactions[i,j]: número de reacciones para cada combinación
  de K_Y y señal.
- P_Ya_given_S[i,j]: distribución condicional P(Ya | S_j, K_Y_vals[i]).
- simulation_times[i,j]: tiempo alcanzado por cada simulación.
- num_states[i,j]: número de estados de Ya en cada distribución.
- reaction_limit_reached[i,j]: indica si se alcanzó el límite
  de reacciones de Ya antes de llegar a final_time.

Notas:
- Las simulaciones se inicializan en los estados estacionarios
  deterministas correspondientes a cada valor de K_Y y señal.
- P(Ya | S) se estima mediante tiempo de permanencia (ergodicidad).
- Las distribuciones permiten calcular I(S;Ya), ruido y rango dinámico.
- El intervalo de señales corresponde al rango de ocupación
  entre {a}% y {b}%.
'''

np.savez(
    OUTPUT_DIR / 'stochastic.npz',
    K_Y_vals=K_Y_vals,
    signal_space=signal_space,
    a=a,
    b=b,
    Sa=Sa,
    Sb=Sb,
    num_signals=num_signals,
    final_time=final_time,
    num_reactions_Ya=num_reactions_Ya,
    reactions=reactions,
    P_Ya_given_S=distribs_Ya_given_S,
    simulation_times=simulation_times,
    num_states=num_states,
    reaction_limit_reached=reaction_limit_reached,
    metadata=metadata_stochastic
)


#%% 11) RESUMEN FINAL

total_simulations = len(K_Y_vals) * len(signal_space)
total_completed = np.sum(reaction_limit_reached)

print('\n========================================')
print('SIMULACIONES Y EXPORTACIÓN FINALIZADAS')
print('========================================')

print(f'Total de simulaciones: {total_simulations}')
print(f'Simulaciones que alcanzaron {num_reactions_Ya} reacciones de Ya: '
      f'{total_completed}/{total_simulations}')

print(f'Tiempo máximo alcanzado: {simulation_times.max():.3e}')
print(f'Tiempo mínimo alcanzado: {simulation_times.min():.3e}')

print(
    f'Número total de distribuciones: '
    f'{distribs_Ya_given_S.size}'
)

print(f'\nResultados guardados en: {OUTPUT_DIR}')
