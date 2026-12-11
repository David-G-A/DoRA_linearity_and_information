#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Sun Aug 24 14:15:41 2025

@author: david
"""

import numpy as np



def normalize_curve(curve, scheme="effective_range", total=None):
    """
    Normaliza una curva de dosis-respuesta.

    Parámetros:
    ----------
    curve : array-like
        Curva de dosis-respuesta.

    scheme : str
        Esquema de normalización:
        
        "effective_range" : normalización por rango efectivo
            R_norm = (R - R_min) / (R_max - R_min)

        "total_range" : normalización por rango total
            R_norm = R / R_Tot

    total : float, optional
        Proteína total R_Tot. Es necesaria cuando scheme="total_range".

    Retorna:
    --------
    curve_norm : numpy.ndarray
        Curva normalizada.
    """

    curve = np.asarray(curve)

    if scheme == "effective_range":

        R_min = curve.min()
        R_max = curve.max()

        if R_max == R_min:
            raise ValueError(
                "No se puede normalizar por rango: "
                "R_max y R_min son iguales."
            )

        curve_norm = (curve - R_min) / (R_max - R_min)

    elif scheme == "total_range":

        if total is None:
            raise ValueError(
                "Debes proporcionar 'total' cuando "
                "scheme='total_range'."
            )

        curve_norm = curve / total

    else:

        raise ValueError(
            "Esquema de normalización no válido. "
            "Usa 'effective_range' o 'total_range'."
        )

    return curve_norm



def signal_space_limits(Rss_norm, S_interval):
    """
    Calcula los puntos S10 y S90 p/ establecer los
    límites del espacio de señales. Los puntos S10
    y S90 corresponden a las concentraciones de señal
    que producen el 10% y el 90% de la respuesta total,
    respectivamente.
    
    Parámetros:
    ----------
    
    Rss_norm: Curva de dosis-respuesta normalizada del
        receptor
    
    S_interval: Intervalo de dosis empleado para la curva
        dosis-respuesta
    
    """
    ten_percent = 0
    ninety_percent = 0
    for i in range(len(Rss_norm)):
        if Rss_norm[i] <= 0.10:
            ten_percent = i
        if Rss_norm[i] <= 0.90:
            ninety_percent = i
    S10 = S_interval[ten_percent]
    S90 = S_interval[ninety_percent]
    
    return (S10, S90)



def effective_doses(curve, dose_interval, percents,
                    scheme='effective_range', total=None):
    """
    Calcula las dosis efectivas (E10, E50, E90, etc.) de una curva dosis-respuesta.

    Parámetros:
    ---------

    curve : array-like
        Curva dosis-respuesta (no necesita estar normalizada)

    dose_interval : array-like
        Intervalo de dosis (señales) usado para construir las curvas

    percents : int, float o iterable
        Porcentaje(s) deseado(s), por ejemplo:
        10
        (10, 50, 90)
    """

    # Normalizar la curva dr (default por rango efectivo)
    curve_norm = normalize_curve(curve, scheme=scheme, total=total)

    dose_interval = np.asarray(dose_interval)

    # convertir a iterable si es número
    single_value = False
    if np.isscalar(percents):
        percents = [percents]
        single_value = True

    # # normalización
    # cmin = curve.min()
    # cmax = curve.max()
    # curve_norm = (curve - cmin) / (cmax - cmin)

    doses = []

    for p in percents:
        target = p / 100
        idx = np.where(curve_norm <= target)[0][-1]
        doses.append(dose_interval[idx])

    if single_value:
        return doses[0]
    
    return tuple(doses)



def DoRA_metric(Yss_norm, Xss_norm):
    """
    Calcula la distancia (DoRA) entre dos curvas de dosis-respuesta

    Parámetros:
    ----------

    Yss_norm:

        Curva de dosis-respuesta normalizada de la respuesta

    Xss_norm:

        Curva de dosis-respuesta normalizada del receptor

    Retorna:
    -------

        1 - Distancia/0.5
    """
    return 1 - (np.trapz(abs(Yss_norm - Xss_norm), Xss_norm) / 0.5)



# def DoRA_metric(Yss_norm, Xss_norm):
    
#     return np.trapz(abs(Yss_norm - Xss_norm), Xss_norm)


# Esta función me la dio ChatGPT. La intención es evaluar linealidad
# aparte de DoRA. Lo que hace es calcular la distancia entre la recta más cercana
def linearity_metric(x, y):
    """
    Métrica de linealidad basada en R^2 del ajuste lineal.

    1 = relación perfectamente lineal
    0 = el ajuste lineal explica muy poco de la variación
    """

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]

    # Ajuste lineal
    slope, intercept = np.polyfit(x, y, 1)

    y_fit = slope * x + intercept

    # Suma de cuadrados residual
    ss_res = np.sum((y - y_fit)**2)

    # Suma de cuadrados total
    ss_tot = np.sum((y - np.mean(y))**2)

    # Caso degenerado
    if ss_tot == 0:
        return 1.0

    R2 = 1 - ss_res / ss_tot

    return np.clip(R2, 0.0, 1.0)