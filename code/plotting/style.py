#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri May 22 23:34:49 2026

@author: david
"""

# plotting/style.py

# Color palette
OKABE_ITO = [
    "#E69F00",  # 0 Orange
    "#56B4E9",  # 1 Sky Blue
    "#009E73",  # 2 Bluish Green
    "#F0E442",  # 3 Yellow
    "#0072B2",  # 4 Blue
    "#D55E00",  # 5 Vermillion
    "#CC79A7",  # 6 Reddish Purple
    "#000000"   # 7 Black
]

PLOT_STYLES_DR_CURVES = {

    "receptor": dict(
        color='#0081a7',
        #linestyle="--",
        lw=3.0
    ),

    "response": dict(
        color='#FFC000',
        #linestyle="-",
        lw=3.0
    )
}


PLOT_STYLES_RELATIONS = {

    "dora_tot": dict(
        color=OKABE_ITO[7],
        #linestyle="-",
        lw=2.0
    ),

    "dora_max": dict(
        color=OKABE_ITO[6],
        #linestyle="-",
        lw=2.0
    ),

    "info": dict(
        color=OKABE_ITO[2],
        linestyle="--",
        #marker="o",
        #markersize=4,
        #markevery=5,
        lw=2
    ),

    "range": dict(
        color=OKABE_ITO[5],
        linestyle="-.",
        lw=2
    ),

    "noise": dict(
        color=OKABE_ITO[1],
        linestyle=":",
        lw=2
    )
}


FONT_SIZES = {
    "title": 14,
    "label": 14,
    "tick": 12,
    "legend": 12
}