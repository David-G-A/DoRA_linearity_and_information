import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import poisson

EXPORT_DIR = '/home/david/Documentos/Doctorado/Proyecto investigación/Proyecto/figures'

# Número de señales
num_signals = 4

signals = np.arange(1, num_signals + 1)
P_S = np.ones(num_signals) / num_signals

# Respuestas posibles
responses = np.arange(0, 85)

# Medias de respuesta para cada señal
# mean_responses = [2, 5, 10, 17]
# mean_responses = [2, 5, 15, 22]
mean_responses = [4, 9, 30, 48]

# Distribuciones condicionales
P_R_given_S = [
    poisson.pmf(responses, mu=mean)
    for mean in mean_responses
]

# Colores compartidos entre ambos paneles
colors = plt.cm.Dark2(np.linspace(0.1, 0.9, num_signals))
# colors = plt.cm.Set2(np.linspace(0.1, 0.9, num_signals))

fig, axes = plt.subplots(1, 2, figsize=(10, 4))

# Distribución de señales
axes[0].bar(
    signals,
    P_S,
    width=0.7,
    color=colors,
    edgecolor='black',
    linewidth=0.8
)

axes[0].set_xlabel('Signal')
axes[0].set_ylabel(r'$P(S)$')
axes[0].set_xticks(signals)
axes[0].set_ylim(0, 0.32)
axes[0].set_title('Input distribution')

# Distribuciones de respuesta
x_smooth = np.linspace(responses.min(), responses.max(), 500)

for i, distribution in enumerate(P_R_given_S):
    y_smooth = np.interp(x_smooth, responses, distribution)

    axes[1].fill_between(
        x_smooth,
        y_smooth,
        color=colors[i],
        alpha=0.22
    )

    axes[1].plot(
        x_smooth,
        y_smooth,
        color=colors[i],
        linewidth=2,
        label=fr'$S_{i+1}$'
    )
    
fig.savefig(
    f"{EXPORT_DIR}/diagram_signals_and_response_distributions.pdf",
    format="pdf",
    bbox_inches="tight",  # recorta espacios en blanco
    dpi=300
)