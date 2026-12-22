import numpy as np, matplotlib.pyplot as plt
N, L = 6290, 1258
D = np.fromfile("../helium/Integraldipole_2000_2_5.dat", sep=" ").reshape(N, N)
E = np.loadtxt("../helium/eigenvalues_2000_2_5.dat")[:, 2]

fig, ax = plt.subplots(1, 2, figsize=(12, 5.5))
im = ax[0].imshow(np.log10(np.abs(D) + 1e-16), cmap="viridis", vmin=-8)
for k in range(1, 5):
    ax[0].axhline(k*L - .5, color="w", lw=.4); ax[0].axvline(k*L - .5, color="w", lw=.4)
ax[0].set_title("log10 |D|, full matrix"); plt.colorbar(im, ax=ax[0])

B = D[0:L, L:2*L]                                   # block (0,1): s -> p
e0, e1 = E[0:L], E[L:2*L]
im = ax[1].pcolormesh(e1, e0, np.log10(np.abs(B) + 1e-16), cmap="viridis", vmin=-8, shading="auto")
ax[1].set_xlabel("E_k (l=1) [a.u.]"); ax[1].set_ylabel("E_j (l=0) [a.u.]")
ax[1].set_title("block (0,1) against energies"); plt.colorbar(im, ax=ax[1])
plt.tight_layout(); plt.savefig("dipole_structure.png", dpi=150)
