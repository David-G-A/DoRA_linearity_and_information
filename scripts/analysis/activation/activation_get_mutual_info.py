#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun May 17 18:27:47 2026

@author: david
"""

#%%

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
import matplotlib.cm as cm
from collections import defaultdict

directory_import = '/home/david/Documentos/Doctorado/Proyecto investigación/Proyecto/data/activation_KY_scan/vary_Kd'

import sys

#directory = r'/home/david/Documentos/Doctorado/Proyecto investigación/Código'

directory = '/home/david/Documentos/Doctorado/Proyecto investigación/Proyecto/scripts'
sys.path.append(directory)
import functions.stochastic as stoch
import functions.information as info
import functions.distributions as distr

#%% CARPETA CON LA QUE SE VA A ATRABAJAR

folder = 'Kd_1e-8'


#%% CARGAR ARCHIVOS

params = np.load(f'{directory_import}/{folder}/params.npz')

stoch_data = np.load(f'{directory_import}/{folder}/stochastic.npz', allow_pickle=True)

print(stoch_data.files)

#%% IMPORTAR VARIABLES

# Parámetros
VOL = params['VOL']
#X_tot = params['X_tot']
#Y_tot = params['X_tot']
num_signals = params['num_signals']
#S_vals = params['S_vals']

# Variables estocástico
K_Y_vals = stoch_data['K_Y_vals']
signal_space = stoch_data['signal_space']
P_Ya_given_S = stoch_data['P_Ya_given_S']
#P_Ya_given_S_np = stoch_data['P_Ya_given_S_np']

#%%

def joint_probability(P_S, P_R_given_S):
    """
    Calcula la probabilidad conjunta P(S,R) a partir
    de la probabilidad marginal P(S) y la probabilidad
    condicional P(R|S)
    """

    P_SR = {}
    for j, s in enumerate(list(P_S.keys())):
        p_s = P_S[s]

        P_R_given_s = P_R_given_S[j]

        for r, p_r_given_s in P_R_given_s.items():
            P_SR[(s, r)] = p_r_given_s * p_s

    return P_SR


def marginalize_response(P_SR):
    """
    Calcula la probabilidad marginal P(R) a partir de
    la probabilidad conjunta P(S,R)
    """

    # Probabilidad marginal P(R)
    P_R = defaultdict(float)

    for (s, r), p_sr in P_SR.items():
        P_R[r] += p_sr

    return P_R


#%%

signal_space_particles = stoch.convert_to_particles(signal_space, VOL)

#%% PRUEBA

# Definimos P(S)
P_S = {s: 1 / num_signals for s in signal_space_particles}

# Calculamos P(S,R) a partir de P(S) y P(R|S)
P_SR = joint_probability(P_S, P_Ya_given_S[0])

# Calculamos P(R) a partir de P(S,R)
P_R = marginalize_response(P_SR)

print(info.mutual_information(P_S, P_R, P_SR))

#%%

MI = []

# Definimos P(S)
P_S = {s: 1 / num_signals for s in signal_space_particles}

for i, _ in enumerate(K_Y_vals):

    # Calculamos P(S,R) a partir de P(S) y P(R|S)
    P_SR = joint_probability(P_S, P_Ya_given_S[i])

    # Calculamos P(R) a partir de P(S,R)
    P_R = marginalize_response(P_SR)

    MI.append(info.mutual_information(P_S, P_R, P_SR))

#%%

resp_range = distr.response_range_from_distributions(P_Ya_given_S)

noise = distr.average_fano_from_distributions(P_Ya_given_S)

#%%

plt.semilogx(K_Y_vals, MI/max(MI))
plt.semilogx(K_Y_vals, resp_range/max(resp_range))
plt.semilogx(K_Y_vals, noise/max(noise))
plt.show()