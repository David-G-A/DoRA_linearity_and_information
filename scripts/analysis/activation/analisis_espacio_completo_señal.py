#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon May 25 18:03:19 2026

@author: david
"""

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Apr 22 15:04:34 2026

@author: david
"""

#%%

import numpy as np
import random
import sys

directory = r'/home/david/Documentos/Doctorado/Proyecto investigación/Proyecto/scripts'
sys.path.append(directory)
import functions.stochastic as stoch
import functions.dose_response as dr
import functions.distributions as distr

directory_export = '/home/david/Documentos/Doctorado/Proyecto investigación/Proyecto/data/activation_KY_scan/complete_signal_space'

np.random.seed(42)
random.seed(42)


#%% 1) PARÁMETROS GLOBALES


# Volumen de la célula
VOL = 167e-15
AVOG = 6.02e23

# Concentraciones totales
X_tot = 1e-8
Y_tot = 1e-8

# Número de concentraciones de señal
num_signals = 61

# Tiempo final de simulación
final_time = 100000000


#%% 2) PARÁMETROS MECANISMO ACTIVACIÓN


# Parámetros cinéticos receptor
k1 = 1000
k2 = 0.0001

# Parámetros cinéticos respuesta
k3 = 0
k4 = 0.0001
k6 = 0

# Intervalo de señal (para curvas dosis-respuesta)
K_d = k2 / k1 # Constante de disociación receptor
S_vals = np.logspace(np.log10(K_d) - 3, np.log10(K_d) + 3, 100)

# Variamos K_Y
K_Y_vals = np.logspace(-11, -6, num=51)


#%% 3) OBTENCIÓN DE CURVAS DOSIS-RESPUESTA


#--- Receptor ---

Xa_curve = (k1*X_tot*S_vals) / (k2 + k1*S_vals)

#--- Respuesta ---

Ya_curves = []
# Curvas dosis-respuesta de Y* variando K_Y
for i, K_Y in enumerate(K_Y_vals):

    k5 = ((k4 + k6*X_tot - k3) / K_Y) - k6

    Ya_curve = ((k3 + k5*Xa_curve) * Y_tot) / (k3 + k4 + k6*X_tot + (k5 - k6)*Xa_curve)
    Ya_curves.append(Ya_curve)


#%% 4) NORMALIZACIÓN DE CURVAS DOSIS-RESPUESTA


#--- Receptor ---

Xa_obs = Xa_curve
Xa_curve_norm = Xa_obs / X_tot # solo norm X_tot

#--- Respuesta ---

Ya_max = np.array([max(i) for i in Ya_curves])
Ya_obs = np.array(Ya_curves)
Ya_curves_norm_tot = Ya_obs / Y_tot # norm Y_tot
Ya_curves_norm_max = Ya_obs / Ya_max[:, None] # norm Y_max


#%% 5) MODELO ESTOCÁSTICO


def model_stoch(X_tot, Y_tot, Xa, Ya, S, k1, k2, k3, k4, k5, k6, VOL, ft, 
                react_num=None, sample_every_dt=None, save_species=None):

    # Convertir concentración en núm. partículas    
    N_X_tot = stoch.convert_to_particles(X_tot, VOL)
    N_Y_tot = stoch.convert_to_particles(Y_tot, VOL)
    N_Xa = stoch.convert_to_particles(Xa, VOL)
    N_Ya = stoch.convert_to_particles(Ya, VOL)
    N_S = stoch.convert_to_particles(S, VOL)

    # Definimos estados iniciales
    Xa_ini = N_Xa
    Ya_ini = N_Ya
    S_ini = N_S
    X_ini = N_X_tot - Xa_ini
    Y_ini = N_Y_tot - Ya_ini

    # Simulación
    x0 = {'S': S_ini, 'X': X_ini, 'Xa': Xa_ini, 'Y': Y_ini, 'Ya': Ya_ini}
    h = {'h1': 'X*S', 'h2': 'Xa', 'h3': 'Y', 'h4': 'Ya', 'h5': 'Xa*Y', 'h6': 'X*Ya'}
    c = {'c1': 'k1/(V*Avog)', 'c2': 'k2', 'c3': 'k3', 'c4': 'k4', 'c5': 'k5/(V*Avog)', 'c6': 'k6/(V*Avog)'}
    params = {'k1': k1, 'k2': k2, 'k3': k3, 'k4': k4, 'k5': k5, 'k6': k6, 'V': VOL, 'Avog': AVOG}
    sm = [
            [-1, -1,  1,  0,  0],
            [ 1,  1, -1,  0,  0],
            [ 0,  0,  0, -1,  1],
            [ 0,  0,  0,  1, -1],
            [ 0,  0,  0, -1,  1],
            [ 0,  0,  0,  1, -1]
        ]

    return stoch.GillespieSSA(x0, h, c, sm, params, final_time, 
                              react_num=react_num,
                              sample_every_dt=sample_every_dt, 
                              save_species=save_species)


#%% 6) CONSTRUCCIÓN DEL ESPACIO DE SEÑALES


# Obtenemos los puntos S10 y S90
S10, S90 = dr.signal_space_limits(Xa_curve_norm, S_vals)

# Creamos el espacio de señales
#signal_space = np.logspace(np.log10(S10), np.log10(S90), num_signals)
signal_space = S_vals

#%% 7) SIMULACIÓN ESTOCÁSTICA


reactions = {}

distribs_Ya_given_S_by_KY = {}

for i, K_Y in enumerate(K_Y_vals):
    print(f'Num: {i}, K_Y: {K_Y}')

    # Constante de equilibrio K_Y
    k5 = ((k4 + k6*X_tot - k3) / K_Y) - k6

    # Diccionarios para guardar trayectorias
    trajectories_dict_Ya = {}

    num_reactions = []

    for j, S in enumerate(signal_space):
        # Estados estacionarios (se toman como estados iniciales)
        Xa_ss = (k1*X_tot*S) / (k2 + k1*S)
        Ya_ss = ((k3 + k5*Xa_ss) * Y_tot) / (k3 + k4 + k6*X_tot + (k5 - k6)*Xa_ss)

        # Simulación estocástica (a partir de los estados estacionarios)
        simul = model_stoch(X_tot, Y_tot, Xa_ss, Ya_ss, S, k1, k2, k3, k4, k5, k6,
                            VOL, final_time, react_num={'Ya':2000}, save_species=['Ya'])

        num_reactions.append(simul.reactions)


        # Guardamos las trayectorias de Y* en un array (results[:, 0] corresponde a Ya)
        trajectories_dict_Ya[j] = np.column_stack((simul.time, simul.results[:, 0]))

    print(f'reactions: {simul.reactions}')
    reactions[i] = num_reactions

    # Guardamos distribuciones para cada tasa
    distribs_Ya_given_S = []
    for j in range(len(signal_space)):
        distr_Ya_given_S = stoch.compute_state_probabilities(trajectories_dict_Ya[j])
        distribs_Ya_given_S.append(distr_Ya_given_S)
    distribs_Ya_given_S_by_KY[K_Y] = distribs_Ya_given_S


#%% 8) EXPORTAR DATOS DE SIMULACIONES


def format_sci(x):
    return f"{x:.0e}".replace("e-0", "e-").replace("e+0", "e+")

Kd_str = format_sci(K_d)

#--- Parámetros ---

metadata_params = """Parámetros de la simulación

Parámetros usados para generar curvas dosis-respuesta y simulaciones estocásticas.

Globales:
VOL: volumen del sistema.
AVOG: número de Avogadro.
X_tot, Y_tot: concentraciones totales.
num_signals: número de señales.
final_time: tiempo final de simulación.

Constantes cinéticas:
k1, k2, k3, k4, k6: constantes de reacción.
k5_vals: valores de k5 calculados a partir de K_Y según la relación del modelo.

Ejes del sistema:
K_Y_vals: barrido del parámetro K_Y.
S_vals: valores de la señal (para curvas dosis-respuesta).

Notas:
- Variables en otros archivos están alineadas con estos ejes.
"""

# Exportar datos parámetros
np.savez(f'{directory_export}/Kd_{Kd_str}/params.npz',
          VOL=VOL,
          AVOG=AVOG,
          X_tot=X_tot,
          Y_tot=Y_tot,
          num_signals=num_signals,
          final_time=final_time,
          k1=k1,
          k2=k2,
          k3=k3,
          k4=k4,
          k5_vals=((k4 + k6*X_tot - k3) / K_Y_vals) - k6,
          k6=k6,
          S_vals=S_vals,
          K_Y_vals=K_Y_vals,
          metadata=metadata_params)


#--- Curvas de dosis-respuesta ---

metadata_dose_response ="""Curvas de dosis-respuesta

Estructura:
Datos organizados como (K_Y_vals[i], S_vals[j]).

Parámetros:
K_d: constante de disociación del receptor.
X_tot, Y_tot: concentraciones totales.

Ejes:
K_Y_vals: valores de K_Y.
S_vals: valores de señal.

Curvas del receptor:
Xa_curve[j]: respuesta del receptor en función de S.
Xa_curve_norm[j]: Xa normalizado por X_tot.

Curvas de la respuesta:
Ya_curves[i][j]: respuesta para (K_Y_vals[i], S_vals[j]).
Ya_curves_norm_max[i][j]: normalización por máximo (por K_Y).
Ya_curves_norm_tot[i][j]: normalización por Y_tot (por K_Y).

Notas:
- Xa depende solo de S; Ya depende de (K_Y, S).
"""

# Exportar datos curvas de dosis-respuesta
np.savez(f'{directory_export}/Kd_{Kd_str}/dose_response_curves.npz',
          K_d=K_d,
          K_Y_vals=K_Y_vals,
          X_tot=X_tot,
          Y_tot=Y_tot,
          S_vals=S_vals,
          Xa_curve=Xa_curve,
          Xa_curve_norm=Xa_curve_norm,
          Ya_curves=np.array(Ya_curves),
          Ya_curves_norm_max=Ya_curves_norm_max,
          Ya_curves_norm_tot=Ya_curves_norm_tot,
          metadata=metadata_dose_response)


#--- Simulación estocástica ---

metadata_stochastic = """Simulación estocástica

Estructura:
Datos organizados como (K_Y_vals[i], signal_space[j]).

Ejes:
K_Y_vals: valores del parámetro K_Y.
signal_space: señales usadas en simulación (subespacio funcional).

Datos:
reactions[i][j]: número de reacciones por especie para (K_Y_vals[i], signal_space[j]).

P_Ya_given_S[i][j]: distribución condicional P(Ya | S_j) como dict {n: p}.

P_Ya_given_S_np[i][j]: distribución condicional P(Ya | S_j) como (n_vals, p_vals).

Notas:
- P(Ya | S) se estima por tiempo de permanencia (ergodicidad).
- Permite reconstruir P(Ya), I(S;Ya), ruido (Fano) y rango dinámico.
"""

# Exportar datos simulaciones estocásticas
P_Ya_given_S, P_Ya_given_S_np = distr.convert_distributions(distribs_Ya_given_S_by_KY, K_Y_vals)

np.savez(f'{directory_export}/Kd_{Kd_str}/stochastic.npz',
         K_Y_vals=K_Y_vals,
         signal_space=signal_space,
         reactions=[reactions[i] for i in range(len(K_Y_vals))],
         P_Ya_given_S=P_Ya_given_S,
         P_Ya_given_S_np=np.array(P_Ya_given_S_np, dtype=object),
         metadata=metadata_stochastic)
