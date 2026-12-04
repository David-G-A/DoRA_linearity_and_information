#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Aug 30 15:56:27 2026

@author: david
"""

#%%

"""
En este script se hacen las simulaciones para calcular el rango variando k3 y k4. Se toman k5 = k6.

Pregunta: ¿Qué ocurre con el rango cuando modifico el balance entre k3 y k4, manteniendo la linealidad?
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
from models.model_stochastic import model_stoch
import functions.stochastic as stoch
import functions.dose_response as dr
# import functions.distributions as distr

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


#%% 2) PARÁMETROS MECANISMO PUSH-PULL

alpha = 1
beta = 10

# Parámetros cinéticos receptor
# (originales para K_X = 1e-7)
# k1 = 1000
# k2 = 0.0001
k1 = alpha * 10
k2 = alpha * 0.0001

# Parámetros cinéticos respuesta
k5 = k6 = beta * 1e4

num_vals = 31
k3_vals = beta * np.logspace(-6, -2, num_vals)
k4_vals = beta * np.logspace(-6, -2, num_vals)


# Intervalo de señal (para curvas dosis-respuesta)
K_X = k2 / k1 # Constante de disociación receptor
S_vals = np.logspace(np.log10(K_X) - 3, np.log10(K_X) + 3, 100)


#%% 3) EXPORTAR DATOS PARÁMETROS

#--- Parámetros ---

metadata_params = """Parámetros de la simulación

Parámetros utilizados para generar las curvas dosis-respuesta
y las simulaciones estocásticas del mecanismo push-pull.

Globales:
- VOL: volumen del sistema.
- AVOG: número de Avogadro.
- X_tot, Y_tot: concentraciones totales.

Constantes cinéticas:
- k1, k2: constantes de reacción del módulo receptor.
- k3, k4: tasas basales del módulo de respuesta.
- k5_vals: valores de la tasa de activación de Y.
- k6_vals: valores de la tasa de desactivación de Y.

Ejes del sistema:
- S_vals: concentraciones de señal utilizadas para construir
  las curvas dosis-respuesta.
- k5_vals y k6_vals: valores utilizados para el barrido
  de los parámetros k5 y k6.

Notas:
- El análisis corresponde al mecanismo push-pull con k3 = 0 y k4 = 0.
- k5 y k6 se varían de manera independiente.
- Las variables de otros archivos están alineadas con estos ejes.
"""

# Exportar datos parámetros
np.savez(
    f'{DATA_DIR}/k5k6_equal_vary_k3k4/params.npz',
    VOL=VOL,
    AVOG=AVOG,
    X_tot=X_tot,
    Y_tot=Y_tot,
    k1=k1,
    k2=k2,
    k3_vals=k3_vals,
    k4_vals=k4_vals,
    k5=k5,
    k6=k6,
    S_vals=S_vals,
    metadata=metadata_params)


#%% 4) OBTENCIÓN DE CURVAS DOSIS-RESPUESTA


#--- Receptor ---

Xa_curve = (k1*X_tot*S_vals) / (k2 + k1*S_vals)

#--- Respuesta ---

Ya_curves = np.empty(
    (len(k3_vals), len(k4_vals), len(S_vals))
)

# Curvas dosis-respuesta de Y* variando k5 y k6
for i, k3 in enumerate(k3_vals):
    for j, k4 in enumerate(k4_vals):

        Ya_curves[i, j, :] = (
            ((k3 + k5*Xa_curve) * Y_tot)
            / (k3 + k4 + k6*X_tot + (k5 - k6)*Xa_curve)
        )


#%% 5) NORMALIZACIÓN DE CURVAS DOSIS-RESPUESTA

# #--- Receptor ---
# Xa_obs = Xa_curve
# Xa_curve_norm = Xa_curve / X_tot # solo norm X_tot

# #--- Respuesta ---
# Ya_obs = np.array(Ya_curves)

# # Máximo de cada curva Ya_curves[i, j, :]
# Ya_max = np.max(Ya_obs, axis=2)

# # Normalización por Y_tot
# Ya_curves_norm_tot = Ya_obs / Y_tot

# # Normalización por el máximo de cada curva
# Ya_curves_norm_max = Ya_obs / Ya_max[:, :,  None]


#%% 6) EXPORTAR DATOS CURVAS DOSIS-RESPUESTA

#--- Curvas de dosis-respuesta ---

metadata_dose_response = """Curvas de dosis-respuesta

Estructura:
Los datos están organizados según los ejes
(k5_vals[i], k6_vals[j], S_vals[l]).

Para cada combinación de los parámetros k5 y k6
se calcula una curva dosis-respuesta en función de S.

Ejes:
- k5_vals: valores de k5 utilizados en el barrido.
- k6_vals: valores de k6 utilizados en el barrido.
- S_vals: concentraciones de señal utilizadas para
  calcular las curvas dosis-respuesta.

Datos:
- Xa_curve[l]: respuesta del receptor Xa en función
  de S_vals[l].
- Xa_curve_norm[l]: Xa normalizado por X_tot.
- Ya_curves[i,j,l]: respuesta Ya correspondiente a
  k5_vals[i], k6_vals[j] y S_vals[l].
- Ya_curves_norm_tot[i,j,l]: Ya normalizado por Y_tot.

Parámetros:
- K_X: constante de disociación del receptor,
  K_X = k2/k1.
- X_tot, Y_tot: concentraciones totales de X y Y.

Notas:
- Xa depende únicamente de la concentración de señal S.
- Ya depende de S y de los parámetros k5 y k6.
- El mecanismo push-pull se considera con k3 = 0 y k4 = 0.
- En este caso, Y_tot corresponde al máximo de Ya.
"""

# Exportar datos curvas de dosis-respuesta
np.savez(
    f'{DATA_DIR}/k5k6_equal_vary_k3k4/dose_response_curves.npz',
    K_X=K_X,
    k3_vals=k3_vals,
    k4_vals=k4_vals,
    k5=k5,
    k6=k6,
    X_tot=X_tot,
    Y_tot=Y_tot,
    S_vals=S_vals,
    Xa_curve=Xa_curve,
    Ya_curves=Ya_curves,
    metadata=metadata_dose_response
)


#%% 7) CONSTRUCCIÓN DEL ESPACIO DE SEÑALES

# Tomamos el intervalo Sa-Sb
a = 0
b = 100
Sa, Sb = dr.effective_doses(Xa_curve, S_vals, (a, b))

# Número de concentraciones de señal
num_signals = 61

# Creamos el espacio de señales
signal_space = np.logspace(np.log10(Sa), np.log10(Sb), num_signals)



#%% 8) SIMULACIONES ESTOCÁSTICAS

# Tiempo final de simulación
final_time = 1e7

# Arrays para guardar resultados
reactions = np.empty(
    (len(k3_vals), len(k4_vals), len(signal_space)),
    dtype=object
)

# distribs_Xa_given_S = np.empty(
#     (len(k3_vals), len(k4_vals), len(signal_space)),
#     dtype=object
# )

distribs_Ya_given_S = np.empty(
    (len(k3_vals), len(k4_vals), len(signal_space)),
    dtype=object
)


for i, k3 in enumerate(k3_vals):
    for j, k4 in enumerate(k4_vals):

        print(f'k3_idx:{i}, k4_idx:{j}')

        for k, S in enumerate(signal_space):

            # Estados estacionarios (se toman como estados iniciales)
            Xa_ss = (k1*X_tot*S) / (k2 + k1*S)

            Ya_ss = (
                ((k3 + k5 * Xa_ss) * Y_tot)
                / (k3 + k4 + k6 * X_tot + (k5 - k6) * Xa_ss)
            )

            # Simulación estocástica (a partir de los estados estacionarios)
            simul = model_stoch(
                X_tot, Y_tot,
                Xa_ss, Ya_ss,
                S,
                k1, k2, k3, k4, k5, k6,
                VOL, final_time,
                react_num={'Ya': 5000},
                save_species=['Ya']
            )

            # if k%10 == 0:
            #     print(f'signal_idx:{k}')
            #     print(f"Tiempo simulado: {simul.time[-1]:.2f} s")
            #     print(f"Reacciones de Ya: {simul.reactions['Ya']}")
            #     simul.plot()

            # Número de reacciones
            reactions[i, j, k] = simul.reactions

            # # Trayectoria de Xa
            # trajectory_Xa = np.column_stack(
            #     (simul.time, simul.results[:, simul.elements.index('Xa')])
            # )

            # Trayectoria de Ya
            trajectory_Ya = np.column_stack(
                (simul.time, simul.results[:, simul.elements.index('Ya')])
            )

            # # Distribución de Xa
            # distribs_Xa_given_S[i, j, k] = (
            #     stoch.compute_state_probabilities(
            #         trajectory_Xa
            #     )
            # )

            # Distribución de Ya
            distribs_Ya_given_S[i, j, k] = (
                stoch.compute_state_probabilities(
                    trajectory_Ya
                )
            )
        # print()


#%% 9) EXPORTAR DATOS DE SIMULACIONES ESTOCÁSTICAS

#--- Metadatos ---

metadata_stochastic = """Simulación estocástica

Estructura:
Los datos están organizados según los ejes
(k3_vals[i], k4_vals[j], signal_space[k]).

Para cada combinación de los parámetros k3 y k4
se simula una trayectoria estocástica para cada
concentración de señal.

Ejes:

* k3_vals: valores de k3 utilizados en las simulaciones.
* k4_vals: valores de k4 utilizados en las simulaciones.
* signal_space: concentraciones de señal utilizadas
  en las simulaciones estocásticas.
* El índice i de los datos corresponde a k3_vals[i].
* El índice j de los datos corresponde a k4_vals[j].
* El índice k de los datos corresponde a signal_space[k].

Parámetros del mecanismo:

* k5 y k6: tasas de activación y desactivación de Y,
  respectivamente. Se mantienen constantes e iguales
  durante todo el barrido, k5 = k6.

Parámetros de simulación:

* num_signals: número de concentraciones de señal simuladas.
* final_time: tiempo final de cada simulación.
* react_num={'Ya': 2000}: número de reacciones objetivo
  utilizado para establecer la duración de la simulación.

Datos:

* reactions[i,j,k]: número de reacciones registradas para
  cada especie durante la simulación correspondiente a
  k3_vals[i], k4_vals[j] y signal_space[k].
* P_Xa_given_S[i,j,k]: distribución condicional
  P(Xa | S_k, k3_i, k4_j), representada como un diccionario
  {n: P(n)}, donde n es el número de partículas de Xa y
  P(n) es la probabilidad de observar n partículas de Xa.
* P_Ya_given_S[i,j,k]: distribución condicional
  P(Ya | S_k, k3_i, k4_j), representada como un diccionario
  {n: P(n)}, donde n es el número de partículas de Ya y
  P(n) es la probabilidad de observar n partículas de Ya.

Condiciones iniciales:

* Las simulaciones se inicializan en los estados estacionarios
  deterministas correspondientes a cada combinación de
  k3, k4 y S.

Estimación de distribuciones:

* Las distribuciones P(Xa | S, k3, k4) y
  P(Ya | S, k3, k4) se estiman mediante tiempo de
  permanencia, suponiendo ergodicidad.

Espacio de señales:

* signal_space se construye como un espacio logarítmico
  entre las dosis efectivas Sa y Sb del receptor.
* Sa corresponde al porcentaje a de la respuesta normalizada
  de Xa.
* Sb corresponde al porcentaje b de la respuesta normalizada
  de Xa.
* a y b son los porcentajes utilizados para definir los
  límites inferior y superior del espacio efectivo de señales.

Mecanismo:

* El análisis corresponde al mecanismo push-pull.
* Las tasas k5 y k6 se mantienen iguales y constantes
  durante todo el barrido.
* k3 y k4 se varían independientemente para estudiar
  el efecto de las tasas basales sobre las propiedades
  de la respuesta.

Uso:

* Las distribuciones permiten calcular información mutua,
  ruido (Fano y CV2), rango dinámico y otras propiedades
  de las respuestas estocásticas.
  """



#--- Exportar datos ---

np.savez(
    f'{DATA_DIR}/k5k6_equal_vary_k3k4/stochastic.npz',
    k3_vals=k3_vals,
    k4_vals=k4_vals,
    k5=k5,
    k6=k6,
    signal_space=signal_space,
    a=a,
    b=b,
    Sa=Sa,
    Sb=Sb,
    num_signals=num_signals,
    final_time=final_time,
    reactions=reactions,
    P_Ya_given_S=distribs_Ya_given_S,
    metadata=metadata_stochastic
)