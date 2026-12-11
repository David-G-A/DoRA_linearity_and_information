#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Sep 28 10:25:01 2026

@author: david
"""
#%%

import numpy as np
import random
import sys

PROJECT_DIR = (
    '/home/david/Documentos/Doctorado/Proyecto investigación/Proyecto'
)

SCRIPTS_DIR = f'{PROJECT_DIR}/scripts'

sys.path.append(SCRIPTS_DIR)

import functions.stochastic as stoch
import functions.dose_response as dr
from models.model_stochastic import model_stoch


DATA_DIR = f'{PROJECT_DIR}/data/push-pull'

np.random.seed(42)
random.seed(42)


#%% 1) PARÁMETROS GLOBALES


# Volumen de la célula
VOL = 167e-15
AVOG = 6.02e23

# Concentraciones totales (NO MOVER)
X_tot = 1e-8
Y_tot = 1e-8


#%% 2) PARÁMETROS DEL MÓDULO RECEPTOR


# Constantes cinéticas del receptor
k1 = 10
k2 = 0.0001

# Constante de disociación del receptor
K_X = k2 / k1

# Intervalo de señal
S_vals = np.logspace(np.log10(K_X) - 3, np.log10(K_X) + 3, 100)


#%% 3) PARÁMETROS ADIMENSIONALES DEL MÓDULO DE RESPUESTA

# Parámetros adimensionales:

a_vals = np.logspace(-2, 2, 11)
b_vals = np.logspace(-2, 2, 11)
r_vals = np.logspace(-2, 2, 11)


# Escala cinética absoluta
#
# c = k6
#
# Para esta primera exploración usamos
# un único valor.

c = 1e4


# Número total de combinaciones
num_combinations = (
    len(a_vals)
    * len(b_vals)
    * len(r_vals)
)

print(
    f'Número de combinaciones: {num_combinations}'
)


#%% 4) DIRECTORIO DE DATOS

OUTPUT_DIR = (
    f'{DATA_DIR}/'
    'dimensionless_abr'
)


#%% 5) EXPORTAR PARÁMETROS


metadata_params = """Parámetros de la simulación

Esta simulación utiliza una parametrización adimensional
del módulo de respuesta del mecanismo push-pull.

Parámetros adimensionales:

a = k3 / (k6 * X_tot)

    Compara la activación basal de Y con la escala máxima
    de desactivación mediada por X.

b = k4 / (k6 * X_tot)

    Compara la desactivación basal de Y con la escala máxima
    de desactivación mediada por X.

r = k5 / k6

    Compara la activación mediada por X* con la
    desactivación mediada por X.

Escala cinética absoluta:

c = k6

A partir de a, b, r y c se reconstruyen las constantes
cinéticas originales:

k6 = c

k5 = r * c

k3 = a * c * X_tot

k4 = b * c * X_tot

La respuesta estacionaria normalizada depende únicamente
de a, b y r:

y = (a + r*x) /
    (a + b + 1 + (r - 1)*x)

donde:

x = X*/X_tot
y = Y*/Y_tot

La escala c no modifica esta relación estacionaria,
pero determina la escala absoluta de las tasas cinéticas
del módulo de respuesta.

Ejes principales:

- a_vals: valores de a.
- b_vals: valores de b.
- r_vals: valores de r.

Parámetro cinético adicional:

- c: valor utilizado para k6.

Parámetros del receptor:

- k1
- k2
- K_X = k2/k1

Concentraciones totales:

- X_tot
- Y_tot

Señal:

- S_vals
"""


np.savez(
    f'{OUTPUT_DIR}/params.npz',
    VOL=VOL,
    AVOG=AVOG,
    X_tot=X_tot,
    Y_tot=Y_tot,
    k1=k1,
    k2=k2,
    K_X=K_X,
    a_vals=a_vals,
    b_vals=b_vals,
    r_vals=r_vals,
    c=c,
    S_vals=S_vals,
    metadata=metadata_params
)


#%% 6) OBTENCIÓN DE CURVAS DE DOSIS-RESPUESTA


#--- Receptor ---
#
# X*_SS = (k1 * X_tot * S) / (k2 + k1 * S)

Xa_curve = (k1 * X_tot * S_vals/ (k2 + k1 * S_vals))


#--- Respuesta ---

# Estructura:
#
# Ya_curves[i, j, k, l]
#
# i -> a
# j -> b
# k -> r
# l -> S


Ya_curves = np.empty(
    (
        len(a_vals),
        len(b_vals),
        len(r_vals),
        len(S_vals)
    )
)


# También guardamos los parámetros físicos
# correspondientes a cada combinación.

k3_grid = np.empty(
    (
        len(a_vals),
        len(b_vals),
        len(r_vals)
    )
)

k4_grid = np.empty(
    (
        len(a_vals),
        len(b_vals),
        len(r_vals)
    )
)

k5_grid = np.empty(
    (
        len(a_vals),
        len(b_vals),
        len(r_vals)
    )
)

k6_grid = np.empty(
    (
        len(a_vals),
        len(b_vals),
        len(r_vals)
    )
)


for i, a_dim in enumerate(a_vals):

    for j, b_dim in enumerate(b_vals):

        for m, r in enumerate(r_vals):

            #----------------------------------
            # Reconstrucción de parámetros
            # físicos
            #----------------------------------

            k6 = c
            k5 = r * c

            k3 = a_dim * c * X_tot
            k4 = b_dim * c * X_tot


            # Guardar parámetros físicos

            k3_grid[i, j, m] = k3
            k4_grid[i, j, m] = k4
            k5_grid[i, j, m] = k5
            k6_grid[i, j, m] = k6


            #----------------------------------
            # Curva dosis-respuesta
            #----------------------------------

            Ya_curves[i, j, m, :] = (
                ((k3 + k5 * Xa_curve) * Y_tot)
                / (k3 + k4 + k6 * X_tot + (k5 - k6) * Xa_curve)
            )



#%% 9) EXPORTAR CURVAS DOSIS-RESPUESTA


metadata_dose_response = """Curvas de dosis-respuesta

Estructura de Ya_curves:

Ya_curves[i,j,m,l]

i -> a_vals[i]
j -> b_vals[j]
m -> r_vals[m]
l -> S_vals[l]

Ya_curves contiene Y* en unidades de concentración.

Ya_curves_norm contiene Y*/Y_tot.

Xa_curve contiene X*.

Xa_curve_norm contiene X*/X_tot.

Los parámetros físicos k3, k4, k5 y k6 utilizados
para cada combinación se encuentran en:

k3_grid[i,j,m]
k4_grid[i,j,m]
k5_grid[i,j,m]
k6_grid[i,j,m]

Reconstrucción:

k6 = c

k5 = r*c

k3 = a*c*X_tot

k4 = b*c*X_tot
"""


np.savez(
    f'{OUTPUT_DIR}/dose_response_curves.npz',

    # Parámetros adimensionales
    a_vals=a_vals,
    b_vals=b_vals,
    r_vals=r_vals,

    # Escala cinética
    c=c,

    # Parámetros físicos
    k3_grid=k3_grid,
    k4_grid=k4_grid,
    k5_grid=k5_grid,
    k6_grid=k6_grid,

    # Parámetros receptor
    k1=k1,
    k2=k2,
    K_X=K_X,

    # Concentraciones
    X_tot=X_tot,
    Y_tot=Y_tot,

    # Señal
    S_vals=S_vals,

    # Curvas
    Xa_curve=Xa_curve,
    Ya_curves=Ya_curves,

    metadata=metadata_dose_response
)


#%% 10) CONSTRUCCIÓN DEL ESPACIO DE SEÑALES


# Intervalo efectivo de la respuesta del receptor
# Tomamos el intervalo Sa-Sb
a = 1
b = 99

Sa, Sb = dr.effective_doses(Xa_curve, S_vals, (a, b))


# Número de concentraciones de señal
num_signals = 61


# Espacio de señales
signal_space = np.logspace(np.log10(Sa), np.log10(Sb), num_signals)


#%% 11) SIMULACIONES ESTOCÁSTICAS


# Tiempo máximo de simulación
final_time = 1e7

# Núm. de reacciones
reactions = 5000

# Arrays de resultados
#
# Estructura:
#
# [a, b, r, señal]

reactions = np.empty(
    (
        len(a_vals),
        len(b_vals),
        len(r_vals),
        len(signal_space)
    ),
    dtype=object
)


distribs_Ya_given_S = np.empty(
    (
        len(a_vals),
        len(b_vals),
        len(r_vals),
        len(signal_space)
    ),
    dtype=object
)


#--------------------------------------
# Barrido de parámetros
#--------------------------------------
count = 1

for i, a_dim in enumerate(a_vals):

    for j, b_dim in enumerate(b_vals):

        for m, r in enumerate(r_vals):


            #----------------------------------
            # Reconstrucción de parámetros
            #----------------------------------

            k6 = c
            k5 = r * c

            k3 = a_dim * c * X_tot
            k4 = b_dim * c * X_tot


            print(
                f'Combinación: {count}/{num_combinations} | '
                f'a_idx:{i}, '
                f'b_idx:{j}, '
                f'r_idx:{m} | '
                f'a={a_dim:.3g}, '
                f'b={b_dim:.3g}, '
                f'r={r:.3g}'
            )


            #----------------------------------
            # Barrido de señales
            #----------------------------------

            for q, S in enumerate(signal_space):


                #----------------------------------
                # Estado estacionario del receptor
                #----------------------------------

                Xa_ss = (k1 * X_tot * S) / (k2 + k1 * S)


                #----------------------------------
                # Estado estacionario de Y
                #----------------------------------

                Ya_ss = (
                    ((k3 + k5 * Xa_ss) * Y_tot)
                    / (k3 + k4 + k6 * X_tot + (k5 - k6) * Xa_ss)
                )


                #----------------------------------
                # Simulación Gillespie
                #----------------------------------

                simul = model_stoch(
                    X_tot, Y_tot,
                    Xa_ss, Ya_ss,
                    S,
                    k1, k2, k3, k4, k5, k6,
                    VOL,
                    final_time,
                    react_num={'Ya': reactions},
                    save_species=['Ya']
                )

                # if q%10 == 0:
                    #     print(f'signal_idx:{q}')
                    #     print(f"Tiempo simulado: {simul.time[-1]:.2f} s")
                    #     print(f"Reacciones de Ya: {simul.reactions['Ya']}")
                    #     simul.plot()

                #----------------------------------
                # Número de reacciones
                #----------------------------------

                reactions[i, j, m, q] = simul.reactions


                #----------------------------------
                # Trayectoria de Ya
                #----------------------------------

                trajectory_Ya = np.column_stack(
                    (simul.time, simul.results[:, simul.elements.index('Ya')])
                )


                #----------------------------------
                # Distribución de Ya
                #----------------------------------

                distribs_Ya_given_S[i, j, m, q] = (
                    stoch.compute_state_probabilities(
                        trajectory_Ya
                    )
                )

            count += 1
            # print()


#%% 12) EXPORTAR RESULTADOS ESTOCÁSTICOS


metadata_stochastic = f"""Simulación estocástica

La simulación utiliza los parámetros adimensionales:

a = k3 / (k6 * X_tot)

b = k4 / (k6 * X_tot)

r = k5 / k6

y la escala cinética:

c = k6.

Los parámetros físicos se reconstruyen como:

k6 = c

k5 = r*c

k3 = a*c*X_tot

k4 = b*c*X_tot


Estructura de los datos:

reactions[i,j,m,q]

i -> a_vals[i]
j -> b_vals[j]
m -> r_vals[m]
q -> signal_space[q]


P_Ya_given_S[i,j,m,q]

representa la distribución condicional:

P(Ya | S_q, a_i, b_j, r_m)


Condiciones iniciales:

Las simulaciones se inicializan en los estados
estacionarios deterministas correspondientes a cada
combinación de parámetros y concentración de señal.


Espacio de señales:

signal_space se construye utilizando el intervalo
efectivo del receptor, definido entre el 1 % y el 99 %
de su respuesta normalizada.


Parámetros estocásticos:

final_time:
    tiempo máximo de simulación.

react_num:
    {'Ya': {reactions}}

Las simulaciones terminan al alcanzar el tiempo máximo
o el número de reacciones establecido.


Interpretación de los parámetros:

a:
    fuerza relativa de la activación basal.

b:
    fuerza relativa de la desactivación basal.

r:
    balance entre activación y desactivación mediadas
    por el receptor.

c:
    escala cinética absoluta del módulo de respuesta.
"""


np.savez(
    f'{OUTPUT_DIR}/stochastic.npz',

    # Ejes adimensionales
    a_vals=a_vals,
    b_vals=b_vals,
    r_vals=r_vals,

    # Escala cinética
    c=c,

    # Parámetros físicos
    k3_grid=k3_grid,
    k4_grid=k4_grid,
    k5_grid=k5_grid,
    k6_grid=k6_grid,

    # Parámetros receptor
    k1=k1,
    k2=k2,
    K_X=K_X,

    # Concentraciones
    X_tot=X_tot,
    Y_tot=Y_tot,

    # Señales
    signal_space=signal_space,
    a=a,
    b=b,
    Sa=Sa,
    Sb=Sb,
    num_signals=num_signals,

    # Simulación
    final_time=final_time,

    # Resultados
    reactions=reactions,
    P_Ya_given_S=distribs_Ya_given_S,

    metadata=metadata_stochastic
)