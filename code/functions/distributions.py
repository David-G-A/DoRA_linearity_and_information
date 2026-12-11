#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue May 19 00:53:35 2026

@author: david
"""

import numpy as np


def convert_distributions(distribs_dict, K_Y_vals, return_dict=True):
    """
    Convierte un diccionario {K: [ {n: P(n)}, ... ]} a:
    
    1) Lista indexada: distribs_list[i][j]
    2) Lista con arrays: distribs_np[i][j] = (n_vals, p_vals)
    
    Parámetros:
    ----------
    distribs_dict : dict
        Diccionario original con keys = K_Y_vals (floats)
    K_Y_vals : array-like
        Lista/array de valores de K_Y en orden deseado
    return_dict : bool
        Si True, también devuelve la versión tipo lista de diccionarios
    
    Retorna:
    -------
    distribs_list : list
        Estructura indexada (opcional)
    distribs_np : list
        Estructura con arrays (n_vals, p_vals)
    """
    
    distribs_list = []
    distribs_np = []
    
    for K_Y in K_Y_vals:
        distribs_S = distribs_dict[K_Y]
        
        # --- versión lista de dicts (solo reordenada) ---
        if return_dict:
            distribs_list.append(distribs_S)
        
        # --- versión numpy ---
        distribs_S_np = []
        
        for dist_dict in distribs_S:
            # Ordenar por número de partículas importante
            items = sorted(dist_dict.items())
            
            n_vals = np.array([k for k, _ in items], dtype=int)
            p_vals = np.array([v for _, v in items], dtype=float)
            
            distribs_S_np.append((n_vals, p_vals))
        
        distribs_np.append(distribs_S_np)
    
    if return_dict:
        return distribs_list, distribs_np
    else:
        return distribs_np



def response_range_from_distributions(distributions, Y_tot=None, range_type="absolute"):
    """
    Compute the response range from a collection of conditional
    response probability distributions.

    Parameters
    ----------
    distributions : list[dict]
        Collection of response probability distributions,
        one for each stimulus condition.

        Each distribution is represented as:
            {state: probability}

    Y_tot : float, optional
        Total number of response molecules. Required when
        range_type="relative".

    range_type : {"absolute", "relative"}, default="absolute"
        Type of response range to compute.

        "absolute":
            Range in number of response molecules:
                max(<Y_i>) - min(<Y_i>)

        "relative":
            Range normalized by Y_tot:
                [max(<Y_i>) - min(<Y_i>)] / Y_tot

    Returns
    -------
    float
        Response range.
    """

    means = []

    for distribution in distributions:

        mean = sum(
            state * prob
            for state, prob in distribution.items()
        )

        means.append(mean)

    response_range = max(means) - min(means)

    if range_type == "absolute":

        return response_range

    elif range_type == "relative":

        if Y_tot is None:
            raise ValueError(
                "Y_tot must be provided when range_type='relative'."
            )

        return response_range / Y_tot

    else:

        raise ValueError(
            "range_type must be either 'absolute' or 'relative'."
        )



def average_fano_from_distributions(distributions):
    """
    Compute the average Fano factor across a collection of
    conditional response probability distributions.

    Parameters
    ----------
    distributions : list[dict]
        Collection of response probability distributions,
        one for each stimulus condition.

        Each distribution is represented as:
            {state: probability}

    Returns
    -------
    float
        Average Fano factor across stimulus conditions.
    """

    # Valores de Fano por distribución
    distribution_fano_values = []

    for distribution in distributions:

        # Media
        mean = sum(
            state * prob
            for state, prob in distribution.items()
        )

        # Varianza
        var = sum(
            ((state - mean) ** 2) * prob
            for state, prob in distribution.items()
        )

        # Chequeo de valores inválidos
        if not np.isfinite(mean) or not np.isfinite(var) or mean == 0:
            fano = np.nan
        else:
            fano = var / mean

        distribution_fano_values.append(fano)

    # Promedio de los valores Fano de todas las distribuciones
    return np.nanmean(distribution_fano_values)





# def response_range_from_distributions(P_Ya_given_S):
#     """
#     Compute the response range for each parameter value from conditional
#     response probability distributions.

#     The response range is defined as the difference between the maximum and
#     minimum mean response across all stimulus conditions,

#                     Resp_range = max_i ⟨Y_i⟩ - min_i ⟨Y_i⟩

#     where ⟨Y_i⟩ denotes the mean of the response distribution corresponding
#     to stimulus condition i.

#     Parameters
#     ----------
#     P_Ya_given_S : list[list[dict[int, float]]]
#         Collection of conditional response distributions.

#         P_Ya_given_S[i][j] contains the conditional probability distribution
#         P(Y_a | S_j) corresponding to parameter value i and stimulus condition j.

#     Returns
#     -------
#     list[float]
#         Response range for each parameter value.

#     Examples
#     --------
#     >>> distributions = [
#     ...     [
#     ...         {0: 0.1, 1: 0.9},
#     ...         {0: 0.8, 1: 0.2}
#     ...     ],
#     ...     [
#     ...         {0: 0.3, 1: 0.7},
#     ...         {0: 0.6, 1: 0.4}
#     ...     ]
#     ... ]
#     >>> response_range_from_distributions(distributions)
#     [0.7, 0.3]
#     """

#     response_ranges = []

#     # Iteramos sobre los valores del parámetro (índice i)
#     for distributions_per_parameter in P_Ya_given_S:

#         means = []

#         # Iteramos sobre las señales (índice j)
#         for distribution in distributions_per_parameter:
#             # Media
#             mean = sum(state * prob for state, prob in distribution.items())
#             means.append(mean)

#         response_ranges.append(max(means) - min(means))

#     return np.array(response_ranges)



# def average_fano_from_distributions(P_Ya_given_S):
#     """
#     Compute the average Fano factor for each parameter value from conditional
#     response probability distributions.

#     Parameters
#     ----------
#     P_Ya_given_S : list[list[dict[int, float]]]
#         P_Ya_given_S[i][j] contains the conditional probability distribution
#         P(Y_a | S_j) corresponding to parameter value i and stimulus condition j.

#     Returns
#     -------
#     list[float]
#         Average Fano factor for each parameter value.
#     """

#     # Valores de Fano promedio para cada tasa
#     average_fano_values = []

#     # Iteramos sobre todas las tasas
#     for distributions_per_parameter in P_Ya_given_S:

#         # Valores de fano por distribución
#         distribution_fano_values = []

#         # Iteramos sobre cada señal o distrib
#         for distribution in distributions_per_parameter:

#             # Media
#             mean = sum(state * prob for state, prob in distribution.items())

#             # Varianza
#             var = sum(
#                 ((state - mean) ** 2) * prob 
#                 for state, prob in distribution.items()
#             )

#             # Chequeo de valores inválidos
#             if not np.isfinite(mean) or not np.isfinite(var) or mean == 0:
#                 fano = np.nan
#             else:
#                 fano = var / mean

#             distribution_fano_values.append(fano)

#         # Promedio de valores Fano de todas las distribs
#         average_fano_values.append(np.nanmean(distribution_fano_values))

#     return np.array(average_fano_values)



def average_cv2_from_distributions(distributions_dictionary):
    """
    Calcula el coeficiente de variación al cuadrado (CV^2) promedio 
    asociado a cada parámetro sobre el cual se esté obteniendo un conjunto de trayectorias.
    
    CV^2 = Var(Y*) / <Y*>^2
    """

    CV2_aver_per_rate = {}

    # Iteramos sobre todas las tasas o parámetros
    for param in distributions_dictionary.keys():

        # Valores de CV^2 por distribución
        distribution_CV2_values = []

        # Iteramos sobre cada señal o distribución
        for idx, distr in enumerate(distributions_dictionary[param]):
            # Media y varianza
            mean = sum(value * prob for value, prob in distr.items())
            var = sum(((value - mean) ** 2) * prob for value, prob in distr.items())

            # Chequeo de valores inválidos
            if not np.isfinite(mean) or not np.isfinite(var) or mean == 0:
                CV2 = np.nan
            else:
                CV2 = var / mean**2

            distribution_CV2_values.append(CV2)

        # Promedio de CV^2 de todas las distribuciones
        avg_CV2 = np.nanmean(distribution_CV2_values)
        CV2_aver_per_rate[param] = avg_CV2

    return CV2_aver_per_rate
