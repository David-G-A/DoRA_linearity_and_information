#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sat Mar  7 16:08:15 2026

@author: david
"""

import sys

directory = r'/home/david/Documentos/Doctorado/Proyecto investigación/Proyecto/scripts'
sys.path.append(directory)
import functions.stochastic as stoch


# Número de Avogadro
AVOG = 6.02e23 

# # Modelo concertado estocástico
# def model_stoch(X_Tot, Y_Tot, Xa, Ya, S, k1, k2, k3, k4, k5, k6, VOL, ft, 
#                 react_num=None, sample_every_dt=None, save_species=None):

#     # Convertir concentración en núm. partículas    
#     N_X_Tot = stoch.convert_to_particles(X_Tot, VOL)
#     N_Y_Tot = stoch.convert_to_particles(Y_Tot, VOL)
#     N_Xa = stoch.convert_to_particles(Xa, VOL)
#     N_Ya = stoch.convert_to_particles(Ya, VOL)
#     N_S = stoch.convert_to_particles(S, VOL)

#     # Definimos estados iniciales
#     Xa_ini = N_Xa
#     Ya_ini = N_Ya
#     S_ini = N_S
#     X_ini = N_X_Tot - Xa_ini
#     Y_ini = N_Y_Tot - Ya_ini

#     # Simulación
#     x0 = {'S': S_ini, 'X': X_ini, 'Xa': Xa_ini, 'Y': Y_ini, 'Ya': Ya_ini}
#     h = {'h1': 'X*S', 'h2': 'Xa', 'h3': 'Y', 'h4': 'Ya', 'h5': 'Xa*Y', 'h6': 'X*Ya'}
#     c = {'c1': 'k1/(V*Avog)', 'c2': 'k2', 'c3': 'k3', 'c4': 'k4', 'c5': 'k5/(V*Avog)', 'c6': 'k6/(V*Avog)'}
#     params = {'k1': k1, 'k2': k2, 'k3': k3, 'k4': k4, 'k5': k5, 'k6': k6, 'V': VOL, 'Avog': AVOG}
#     sm = [
#             [-1, -1,  1,  0,  0],
#             [ 1,  1, -1,  0,  0],
#             [ 0,  0,  0, -1,  1],
#             [ 0,  0,  0,  1, -1],
#             [ 0,  0,  0, -1,  1],
#             [ 0,  0,  0,  1, -1]
#         ]

#     return stoch.GillespieSSA(x0, h, c, sm, params, ft, 
#                               react_num=react_num,
#                               sample_every_dt=sample_every_dt, 
#                               save_species=save_species)

# Modelo concertado estocástico
def model_stoch(X_Tot, Y_Tot, Xa, Ya, S, k1, k2, k3, k4, k5, k6,
                VOL, ft, react_num=None, sample_every_dt=None,
                save_species=None, store_trajectory=True,
                distribution_species=None):

    # Convertir concentración en núm. partículas    
    N_X_Tot = stoch.convert_to_particles(X_Tot, VOL)
    N_Y_Tot = stoch.convert_to_particles(Y_Tot, VOL)
    N_Xa = stoch.convert_to_particles(Xa, VOL)
    N_Ya = stoch.convert_to_particles(Ya, VOL)
    N_S = stoch.convert_to_particles(S, VOL)

    # Definimos estados iniciales
    Xa_ini = N_Xa
    Ya_ini = N_Ya
    S_ini = N_S
    X_ini = N_X_Tot - Xa_ini
    Y_ini = N_Y_Tot - Ya_ini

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

    return stoch.GillespieSSA(
        x0, h, c, sm, params, ft,
        react_num=react_num,
        sample_every_dt=sample_every_dt,
        save_species=save_species,
        store_trajectory=store_trajectory,
        distribution_species=distribution_species
    )
