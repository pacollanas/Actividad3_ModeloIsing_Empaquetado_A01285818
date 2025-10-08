import numpy as np
import matplotlib.pyplot as plt

# ============================
# Parámetros iniciales
# ============================
L = 20              # Tamaño de la red LxL
N = L * L           # Número de spins
J = 1.0             # Interacción
B = 0.0             # Campo externo
n_steps = 5000      # Pasos de Monte Carlo

"Aqui se inicia la red con spines aleatorios [-1,1]"
def red_random(L):
    return np.random.choice([-1, 1], size=(L, L))

def magnetizacion(red):
    """ Magnetización por spin (normalizada). """
    return np.sum(red)/N # 1/N \sum{S_i}

# Aquí la energía total del sistema se calcula visitando al i,j spin, iterando con sus vecinos
def hamilton(red):
    """ Calcula la energía total del sistema (Hamiltoniano). """
    E = 0
    for i in range(L):
        for j in range(L):
            S = red[i, j]
            # Vecinos con condiciones periódicas
            vecinos = red[(i+1)%L, j] + red[i, (j+1)%L] + red[(i-1)%L, j] + red[i, (j-1)%L]
            # el % es para condiciones de frontera periódicas, o sea que los vecinos del final de la red sean los del principio
            E += -(J * S * vecinos) + B * S  # Atiende al -J\sum{S_i*S_j} + B\sum{S_i}
    return E / 2.0   # cada interacción se cuenta dos veces porque le toco ser vecino de algun spin

def metropolis(red, T):
    """ Realiza un intento de Metropolis (un spin). """
    i, j = np.random.randint(0, L), np.random.randint(0, L)
    S = red[i, j]
    vecinos = red[(i+1)%L, j] + red[i, (j+1)%L] + red[(i-1)%L, j] + red[i, (j-1)%L]
    dE = 2 * J * S * vecinos # Esta es la propuesta de cambio de energía para cambio de un estado actual a uno propuesto
    # Condición de aceptación
    if dE < 0 or np.random.rand() < np.exp(-dE / T):
        red[i, j] *= -1
    return red


def montecarlo(red, T):
    """ Un paso de Monte Carlo = N intentos de Metropolis """
    for nmetropolis in range(N):
        red = metropolis(red, T)
    return red

# ============================
# Simulación para varias T
# ============================

Ts = [1.5, 2.3, 3.0]
resultados = {}

for T in Ts:
    red = red_random(L)
    energias = []
    mags = []

    for step in range(n_steps):
        red = montecarlo(red, T)
        if step % 10 == 0:  # muestreo cada 10 pasos
            energias.append(hamilton(red) / N)   # energía por spin -1/N \sum{S_i*S_j}, como ya se definió lo negativo, solo se divide por N
            mags.append(magnetizacion(red)) # magnetización por spin

    resultados[T] = {
        "final": red.copy(),
        "E": np.array(energias),
        "M": np.array(mags)
    }

# ============================
# Graficar configuraciones finales
# ============================
fig, axs = plt.subplots(1, len(Ts), figsize=(12, 4))

for ax, T in zip(axs, Ts):
    im = ax.imshow(resultados[T]["final"], cmap="gnuplot2", vmin=-1, vmax=1)
    ax.set_title(f"T = {T}")
    #ax.axis('off')  # Opcional: oculta los ejes para enfoque visual
    # Agregar barra de color (colorbar) al lado derecho de cada imagen
    cbar = plt.colorbar(im, ax=ax, shrink=0.7, ticks=[-1, 1])
    cbar.ax.set_yticklabels(['-1', '1'])  # Etiquetas personalizadas
    cbar.set_label('Spin', rotation=270, labelpad=15)
plt.suptitle("Configuraciones finales de spins")
plt.tight_layout()
plt.show()

# ============================
# Graficar energía y magnetización vs pasos
# ============================
fig, axs = plt.subplots(2, len(Ts), figsize=(14, 6))
for j, T in enumerate(Ts):
    axs[0, j].plot(resultados[T]["E"],color='blue')
    axs[0, j].set_title(f"Energía por spin vs pasos (T={T})"); axs[0, j].set_xlabel("Pasos de Monte Carlo"); axs[0, j].set_ylabel("Energía por spin")
    axs[1, j].plot(resultados[T]["M"],color='red')
    axs[1, j].set_title(f"Magnetización por spin vs pasos (T={T})"); axs[1, j].set_xlabel("Pasos de Monte Carlo"); axs[1, j].set_ylabel("Magnetización por spin")
plt.tight_layout()
plt.show()

# ============================
# Promedios y varianzas con distribución de Boltzmann-Gibbs
# ============================
kb = 1  # Unidades arbitrarias

def calcular_con_boltzmann(datos, T):
    datos = np.array(datos)
    # Calculamos probabilidades Boltzmann-Gibbs
    pesos = np.exp(-datos / (kb * T))
    Z = np.sum(pesos)
    probs = pesos / Z  # Distribución normalizada

    valor_esperado = np.sum(datos * probs)
    valor_cuadrado = np.sum((datos**2) * probs)
    varianza = valor_cuadrado - valor_esperado**2

    return valor_esperado, varianza

# ============================
# Barrido en T con Boltzmann-Gibbs
# ============================
Tsweep = np.linspace(1.5, 3.0, 10)
E_prom, M_prom, E_var, M_var = [], [], [], []

for T in Tsweep:
    red = red_random(L)
    for step in range(n_steps):
        red = montecarlo(red, T)

    # Calcular observables en estado estacionario
    datos_E = []
    datos_M = []
    for step in range(n_steps):
        red = montecarlo(red, T)
        datos_E.append(hamilton(red) / N)
        datos_M.append(magnetizacion(red))

    # Convertir a arrays
    datos_E = np.array(datos_E)
    datos_M = np.array(datos_M)

    # Calcular valores esperados y varianzas con Boltzmann-Gibbs
    E_avg, E_varianza = calcular_con_boltzmann(datos_E, T)
    M_avg, M_varianza = calcular_con_boltzmann(np.abs(datos_M), T)  # |M| como en tu código original
    if any(np.isclose(T, t, atol=0.05) for t in [1.5, 2.3, 3.0]):
        print(f"T={T:.2f} | <E>={E_avg:.4f}, Var(E)={E_varianza:.4f} | <|M|>={M_avg:.4f}, Var(M)={M_varianza:.4f}")

    E_prom.append(E_avg)
    M_prom.append(M_avg)
    E_var.append(E_varianza)
    M_var.append(M_varianza)


# Graficar vs T
fig, axs = plt.subplots(2, 2, figsize=(10, 8))
axs[0,0].plot(Tsweep, E_prom, 'o-'); axs[0,0].set_title("<E> vs T"); axs[0,0].set_xlabel("Temperatura"); axs[0,0].set_ylabel("<E>")
axs[0,1].plot(Tsweep, M_prom, 'o-'); axs[0,1].set_title("<|M|> vs T"); axs[0,1].set_xlabel("Temperatura"); axs[0,1].set_ylabel("<|M|>")
axs[1,0].plot(Tsweep, E_var, 'o-'); axs[1,0].set_title("Var(E) vs T"); axs[1,0].set_xlabel("Temperatura"); axs[1,0].set_ylabel("Var(E)")
axs[1,1].plot(Tsweep, M_var, 'o-'); axs[1,1].set_title("Var(M) vs T"); axs[1,1].set_xlabel("Temperatura"); axs[1,1].set_ylabel("Var(M)")
plt.tight_layout()
plt.show()
