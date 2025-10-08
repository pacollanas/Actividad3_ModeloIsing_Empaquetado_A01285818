import numpy as np
import matplotlib.pyplot as plt
import time

# -------------------------
# Parámetros
# -------------------------
L = 25.0
N_a, N_b = 100, 50
r_a, r_b = 1.0, 0.75
radii = np.concatenate([np.full(N_a, r_a), np.full(N_b, r_b)])
N = len(radii)
rng = np.random.default_rng(0)

# -------------------------
# Energía total (traslape cuadrático)
# -------------------------
def energy(positions, radii, L):
    dx = positions[:, 0][:, None] - positions[:, 0]
    dy = positions[:, 1][:, None] - positions[:, 1]
    d = np.hypot(dx, dy)
    rsum = radii[:, None] + radii
    # solo i<j
    mask = np.triu(np.ones((N, N), dtype=bool), 1)
    overlap = np.maximum(0.0, rsum - d)
    E_pairs = np.sum((overlap[mask]) ** 2)
    # Fronteras (cuadrado)
    E_bound = np.sum(np.maximum(0.0, radii - positions[:, 0]) ** 2)
    E_bound += np.sum(np.maximum(0.0, positions[:, 0] + radii - L) ** 2)
    E_bound += np.sum(np.maximum(0.0, radii - positions[:, 1]) ** 2)
    E_bound += np.sum(np.maximum(0.0, positions[:, 1] + radii - L) ** 2)
    return E_pairs + E_bound

# -------------------------
# Colocación inicial greedy (mayor radio primero)
# -------------------------
def greedy_place(radii, L, max_tries_per_disk=3000):
    N = len(radii)
    order = np.argsort(-radii)  # índices por radio descendente
    pos = np.zeros((N, 2))
    placed = []  # índices ya ubicados
    for idx in order:
        r = radii[idx]
        best = None
        best_ov = np.inf
        success = False
        for t in range(max_tries_per_disk):
            cand = rng.uniform(r, L - r, size=2)
            if len(placed) == 0:
                pos[idx] = cand
                placed.append(idx)
                success = True
                break
            ps = pos[placed]
            dists = np.hypot(cand[0] - ps[:, 0], cand[1] - ps[:, 1])
            overlaps = (r + radii[placed]) - dists
            total_ov = np.sum(np.maximum(0.0, overlaps) ** 2)
            if np.all(overlaps <= 0.0):
                pos[idx] = cand
                placed.append(idx)
                success = True
                break
            if total_ov < best_ov:
                best_ov = total_ov
                best = cand.copy()
        if not success:
            # no encontró posición libre; coloca la mejor tentativa (menor traslape)
            if best is None:
                best = rng.uniform(r, L - r, size=2)
            pos[idx] = best
            placed.append(idx)
    return pos

# -------------------------
# Relajación por gradiente (vectorizada)
# -------------------------
def relax_positions(positions, radii, L,
                    tol=1e-6, max_iter=20000, lr0=0.2,
                    max_step=0.6, verbose=False):
    pos = positions.copy()
    E = energy(pos, radii, L)
    lr = lr0
    history = [E]
    eps = 1e-12

    for it in range(max_iter):
        # matrices de distancia
        dx = pos[:, 0][:, None] - pos[:, 0]
        dy = pos[:, 1][:, None] - pos[:, 1]
        d = np.hypot(dx, dy)
        np.fill_diagonal(d, 1.0)  # evita división por 0 para la diagonal
        rsum = radii[:, None] + radii

        # overlaps matriz (simétrica)
        overlap = np.maximum(0.0, rsum - d)
        np.fill_diagonal(overlap, 0.0)

        # vectores unitarios (i->j): (pos_i - pos_j)/d
        ux = dx / (d + eps)
        uy = dy / (d + eps)

        # Fuerza por pares: 2 * overlap * u_ij  (suma sobre j)
        fx_pairs = 2.0 * np.sum(overlap * ux, axis=1)
        fy_pairs = 2.0 * np.sum(overlap * uy, axis=1)

        # Fuerzas de frontera
        left  = np.maximum(0.0, radii - pos[:, 0])
        right = np.maximum(0.0, pos[:, 0] + radii - L)
        down  = np.maximum(0.0, radii - pos[:, 1])
        up    = np.maximum(0.0, pos[:, 1] + radii - L)

        fx = fx_pairs + 2.0 * left - 2.0 * right
        fy = fy_pairs + 2.0 * down - 2.0 * up

        forces = np.stack([fx, fy], axis=1)

        # paso candidato
        step = lr * forces
        max_norm = np.max(np.linalg.norm(step, axis=1))
        if max_norm > max_step and max_norm > 0:
            step *= (max_step / max_norm)

        pos_trial = pos + step
        # mantener dentro de límites
        pos_trial[:, 0] = np.clip(pos_trial[:, 0], radii, L - radii)
        pos_trial[:, 1] = np.clip(pos_trial[:, 1], radii, L - radii)

        E_trial = energy(pos_trial, radii, L)

        if E_trial < E:
            pos = pos_trial
            E = E_trial
            lr *= 1.02  # paso un poco más agresivo si mejora
        else:
            lr *= 0.5  # reducir paso si empeora
            if lr < 1e-9:
                # pequeño "jitter" para escapar mínimos malos
                pos += rng.normal(scale=1e-4, size=pos.shape)
                lr = lr0

        history.append(E)

        if verbose and (it % 200 == 0):
            print(f"it {it:6d}, E = {E:.3e}, lr = {lr:.3e}")

        if E < tol:
            if verbose:
                print(f"Convergió en iter {it}, E={E:.3e}")
            break

    return pos, E, history

# -------------------------
# Ejecutar: colocación inicial + relajación
# -------------------------
t0 = time.time()
print("Haciendo colocación inicial (greedy)...")
pos0 = greedy_place(radii, L, max_tries_per_disk=2500)

E0 = energy(pos0, radii, L)
print(f"E inicial (traslape) = {E0:.6e}")

print("Relajando posiciones (gradiente vectorizado)...")
pos_relaxed, E_relaxed, hist = relax_positions(pos0, radii, L,
                                               tol=1e-6,
                                               max_iter=30000,
                                               lr0=0.25,
                                               max_step=0.5,
                                               verbose=True)
t1 = time.time()
print(f"Traslape final (E) = {E_relaxed:.6e}")
print(f"Tiempo total: {t1 - t0:.2f} s")

# -------------------------
# Fracción de empaquetamiento
# -------------------------
area_disks = np.sum(np.pi * radii**2)
packing_fraction = area_disks / (L**2)
print(f"Fracción de empaquetamiento: {packing_fraction:.6f}")

# -------------------------
# Gráficas
# -------------------------
plt.figure(figsize=(7,4))
plt.plot(hist, lw=1)
plt.yscale("log")
plt.xlabel("Iteración")
plt.ylabel("Traslape total")
plt.title("Evolución del traslape")
plt.grid(True)
plt.show()

# --- Configuración final con colores por tipo de radio ---
fig, ax = plt.subplots(figsize=(6,6))

# Discos grandes (r = 1.0)
mask_large = np.isclose(radii, 1.0)
for (x, y), r in zip(pos_relaxed[mask_large], radii[mask_large]):
    c = plt.Circle((x, y), r, color="turquoise", alpha=0.55, ec="k", lw=0.3)
    ax.add_artist(c)

# Discos pequeños (r = 0.75)
mask_small = np.isclose(radii, 0.75)
for (x, y), r in zip(pos_relaxed[mask_small], radii[mask_small]):
    c = plt.Circle((x, y), r, color="deeppink", alpha=0.55, ec="k", lw=0.3)
    ax.add_artist(c)

# Cuadro y leyenda
ax.set_xlim(0, L)
ax.set_ylim(0, L)
ax.set_aspect("equal")
ax.set_title(f"Traslape final: {E_relaxed:.3e}")
ax.legend(
    handles=[
        plt.Line2D([0], [0], marker='o', color='turquoise', label='r = 1.0', markersize=8, lw=0),
        plt.Line2D([0], [0], marker='o', color='deeppink', label='r = 0.75', markersize=8, lw=0)
    ],
    loc="upper right"
)
plt.show()
