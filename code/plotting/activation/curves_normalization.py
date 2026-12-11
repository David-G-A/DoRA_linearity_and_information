#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu May 21 22:54:02 2026

@author: david
"""

#%%

"""
Para graficar las curvas dosis res puesta de ejemplo: una sin normalizar y una para cada normalización.
"""

#%%

import sys
# My functions and plotting styles
FUNCTIONS_DIR = '/home/david/Documentos/Doctorado/Proyecto investigación/Proyecto/scripts'
sys.path.append(FUNCTIONS_DIR)
import functions.distributions as distr
import functions.information as info
import functions.stochastic as stoch
import functions.dose_response as dr
from plotting.style import PLOT_STYLES_DR_CURVES, FONT_SIZES

# Python libraries
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
import matplotlib.cm as cm
from collections import defaultdict

#%% CONFIGURACIÓN COMÚN

FIGSIZE = (4, 3)

MARGINS = dict(
    left=0.18,
    right=0.95,
    bottom=0.18,
    top=0.95
)

EXPORT_DIR = "/home/david/Documentos/Doctorado/Proyecto investigación/Proyecto/figures"

#%%

plt.rcParams.update({
    "axes.titlesize": FONT_SIZES["title"],
    "axes.labelsize": FONT_SIZES["label"],
    "xtick.labelsize": FONT_SIZES["tick"],
    "ytick.labelsize": FONT_SIZES["tick"],
    "legend.fontsize": FONT_SIZES["legend"]
})


#%% DATOS

S = np.logspace(-3, 3, 1000)

# KX = 1
# KY = 100

# XT = 100
# YT = 120

KX = 1
KY = 40

XT = 100
YT = 120

X = XT * S / (KX + S)
Y = YT * X / (KY + X)

Ymax = np.max(Y)

X_norm_tot = X / XT
Y_norm_tot = Y / YT
Y_norm_max = Y / Ymax

#%% EJEMPLO SIN NORMALIZACIÓN


fig, ax = plt.subplots(figsize=FIGSIZE)

ax.semilogx(S, X,
        **PLOT_STYLES_DR_CURVES['receptor'],
        label=r"$X_{\mathrm{SS}}^*$"
)

ax.semilogx(S, Y,
        **PLOT_STYLES_DR_CURVES['response'],
        label=r"$Y_{\mathrm{SS}}^*$"
)

ax.axhline(YT, ls="--", lw=1.5, color="gray")
ax.axhline(Ymax, ls=":", lw=1.5, color="gray")

ax.text(
    -0.005,
    YT,
    r"$Y_T$",
    transform=ax.get_yaxis_transform(),
    ha="right",
    va="center"
)

ax.text(
    -0.005,
    Ymax,
    r"$Y^*_{SS_{\max}}$",
    transform=ax.get_yaxis_transform(),
    ha="right",
    va="center"
)

ax.set_xscale("log")
ax.set_ylim(-2, 130)

ax.set_xlabel("Log(S)")

ax.set_ylabel("Response")
ax.yaxis.set_label_coords(-0.15, 0.5)

ax.set_xticks([])
ax.set_yticks([])

ax.legend(loc="lower right")

fig.subplots_adjust(**MARGINS)

# fig.savefig(
#     f"{EXPORT_DIR}/example_curves_without_norm.pdf",
#     format="pdf",
#     bbox_inches="tight",  # recorta espacios en blanco
#     dpi=300
# )

print(ax.get_position())
plt.show()

#%%

fig, ax = plt.subplots(figsize=FIGSIZE)

ax.plot(S, X_norm_tot,
        **PLOT_STYLES_DR_CURVES['receptor'],
        label=r"$X_{\mathrm{SS}}^*$"
)

ax.plot(S, Y_norm_tot,
        **PLOT_STYLES_DR_CURVES['response'],
        label=r"$Y_{\mathrm{SS}}^*$"
)

ax.fill_between(
    S,
    X_norm_tot,
    Y_norm_tot,
    color="gray",
    alpha=0.3
)

ax.set_xscale("log")
ax.set_ylim(-0.02, 1.05)

ax.set_xlabel("Log(S)")
ax.set_ylabel("Normalized Response")

ax.set_title(r"Total-protein normalization")

ax.set_xticks([])

ax.set_yticks([1])
ax.set_yticklabels(["1"])

ax.legend(loc="lower right")

fig.subplots_adjust(**MARGINS)

# fig.savefig(
#     f"{EXPORT_DIR}/example_curves_norm_tot.pdf",
#     format="pdf",
#     bbox_inches="tight",  # recorta espacios en blanco
#     dpi=300
# )

print(ax.get_position())
plt.show()

#%%

fig, ax = plt.subplots(figsize=FIGSIZE)

ax.plot(S, X_norm_tot,
        **PLOT_STYLES_DR_CURVES['receptor'],
        label=r"$X_{\mathrm{SS}}^*$"
)

ax.plot(S, Y_norm_max,
        **PLOT_STYLES_DR_CURVES['response'],
        label=r"$Y_{\mathrm{SS}}^*$"
)

ax.fill_between(
    S,
    X_norm_tot,
    Y_norm_max,
    color="gray",
    alpha=0.3
)

ax.set_xscale("log")
ax.set_ylim(-0.02, 1.05)

ax.set_xlabel("Log(S)")
ax.set_ylabel("Normalized Response")

ax.set_title(r"Effective-range normalization")

ax.set_xticks([])

ax.set_yticks([1])
ax.set_yticklabels(["1"])

ax.legend(loc="lower right")

fig.subplots_adjust(**MARGINS)

# fig.savefig(
#     f"{EXPORT_DIR}/example_curves_norm_max.pdf",
#     format="pdf",
#     bbox_inches="tight",  # recorta espacios en blanco
#     dpi=300
# )

print(ax.get_position())
plt.show()



#%%

# FIGSIZE_MAIN = (8, 6)
# FIGSIZE_SINGLE = (4, 3)

# # ======================
# # Datos
# # ======================
# S = np.logspace(-3, 3, 1000)

# KX = 1
# KY = 100
# XT = 100
# YT = 120

# X = XT * S / (KX + S)
# Y = YT * X / (KY + X)

# Ymax = np.max(Y)

# X_norm_tot = X / XT
# Y_norm_tot = Y / YT
# Y_norm_max = Y / Ymax

# # ======================
# # FIGURA
# # ===============EXPORT_DIR = "/home/david/Documentos/Doctorado/Proyecto investigación/Proyecto/figures"=======
# #fig = plt.figure(figsize=(8, 6))
# fig = plt.figure(figsize=FIGSIZE_MAIN)

# gs = fig.add_gridspec(2, 2)

# ax_top = fig.add_subplot(gs[0, :])
# ax_bl  = fig.add_subplot(gs[1, 0])
# ax_br  = fig.add_subplot(gs[1, 1])

# fig.subplots_adjust(left=0.08, right=0.98, bottom=0.08, top=0.92,
#                     wspace=0.3, hspace=0.4)

# # ======================
# # 🔥 AJUSTE DEL PANEL SUPERIOR
# # ======================
# pos = ax_top.get_position()

# center_x = pos.x0 + pos.width / 2

# scale_w = 0.6
# scale_h = 1.4

# shift_x = 0.03   # 👈 DESPLAZAMIENTO A LA IZQUIERDA (ajusta aquí)

# new_width = pos.width * scale_w
# new_height = pos.height * scale_h

# ax_top.set_position([
#     center_x - new_width / 2 - shift_x,  # Para desplazar la figura de arriba
#     pos.y0,
#     new_width,
#     new_height
# ])

# # ======================
# # TOP
# # ======================
# ax_top.plot(S, X, lw=2,
#             label=r"$X_{\mathrm{SS}}^*$")
# ax_top.plot(S, Y, lw=2,
#             label=r"$Y_{\mathrm{SS}}^*$")

# ax_top.axhline(YT, ls="--", lw=1.5, color="gray")
# ax_top.axhline(Ymax, ls=":", lw=1.5, color="gray")

# ax_top.text(-0.005, YT,
#             r"$Y_T$",
#             transform=ax_top.get_yaxis_transform(),
#             ha="right", va="center")

# ax_top.text(-0.005, Ymax,
#             r"$Y^*_{\mathrm{SS}_\max}$",
#             transform=ax_top.get_yaxis_transform(),
#             ha="right", va="center")

# ax_top.set_xscale("log")
# ax_top.set_ylim(-2, 130)

# ax_top.set_xticks([])
# ax_top.set_yticks([])

# ax_top.set_xlabel("Log(S)")
# ax_top.set_ylabel("Response")

# ax_top.legend(
#     loc="center left",
#     bbox_to_anchor=(1.08, 0.5),
#     frameon=True
# )

# ax_top.yaxis.set_label_coords(-0.12, 0.5)
# ax_top.minorticks_off()

# # ======================
# # ABAJO IZQ
# # ======================
# ax_bl.plot(S, X_norm_tot, lw=2)
# ax_bl.plot(S, Y_norm_tot, lw=2)
# ax_bl.fill_between(S, X_norm_tot, Y_norm_tot, color="gray", alpha=0.3)

# ax_bl.set_xscale("log")
# ax_bl.set_ylim(-0.02, 1.05)
# ax_bl.set_xticks([])
# ax_bl.set_yticks([1])
# ax_bl.set_yticklabels(["1"])

# ax_bl.set_xlabel("Log(S)")
# ax_bl.set_ylabel("Response")
# ax_bl.set_title(r"Norm. $Y_T$")

# # ======================
# # ABAJO DER
# # ======================
# ax_br.plot(S, X_norm_tot, lw=2)
# ax_br.plot(S, Y_norm_max, lw=2)
# ax_br.fill_between(S, X_norm_tot, Y_norm_max, color="gray", alpha=0.3)

# ax_br.set_xscale("log")
# ax_br.set_ylim(-0.02, 1.05)
# ax_br.set_xticks([])
# ax_br.set_yticks([1])
# ax_br.set_yticklabels(["1"])

# ax_br.set_xlabel("Log(S)")
# ax_br.set_ylabel("Response")
# ax_br.set_title(r"Norm. $Y^*_{\mathrm{SS}_\max}$")

# export_dir = "/home/david/Documentos/Doctorado/Proyecto investigación/Proyecto/figures"

# fig.savefig(
#     f"{export_dir}/curves_normalization.pdf",
#     format="pdf",
#     bbox_inches="tight",  # recorta espacios en blanco
#     dpi=300
# )

# plt.show()

