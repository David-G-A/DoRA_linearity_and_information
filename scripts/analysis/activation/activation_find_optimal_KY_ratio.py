#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed May 13 14:08:09 2026

@author: david
"""

#%%

import numpy as np
from scipy.integrate import quad

#%% ESTA ES USANDO LA DEFINICIÓN ANTERIOR DE ERROR (INCORRECTA)

# # Integrando del error cuadrático
# def error_integrand(x, r):
#     return (x*(1 - r - x) / (r + x))**2

# # Integral (error function)
# def E(r):
#     result, _ = quad(error_integrand, 0, 1, args=(r,)) 
#     return result

# # Search interval
# r_vals = np.linspace(0.001, 2, 10000)

# # Error values
# E_vals = [E(r) for r in r_vals]

# # Min error
# min_E = min(E_vals)

# # r value that yields min error
# r_opt = r_vals[np.argmin(E_vals)]

# print(min_E)
# print(r_opt)

#%% Activación

from scipy.integrate import quad
import numpy as np

def D(r):
    f = lambda x: abs(x/(r+x) - x)
    return quad(f, 0, 1)[0]

r_vals = np.linspace(0.001, 2, 10000)

D_vals = [D(r) for r in r_vals]

r_opt = r_vals[np.argmin(D_vals)]

print(r_opt)

#%% Activación

from scipy.integrate import quad
import numpy as np

def D(r):
    f = lambda x: abs(x/(r+x) - x)
    return quad(f,0,1)[0]

r_vals = np.linspace(0.01,1,10000)

D_vals = [D(r) for r in r_vals]

r_opt = r_vals[np.argmin(D_vals)]

print(r_opt)

#%% Desrepresión

from scipy.integrate import quad
import numpy as np

def D(r):
    f = lambda x: abs(r/(r + 1 - x) - x)
    return quad(f, 0, 1)[0]

r_vals = np.linspace(0.01, 1, 10000)

D_vals = [D(r) for r in r_vals]

r_opt = r_vals[np.argmin(D_vals)]

print(r_opt)