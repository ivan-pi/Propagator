import numpy as np, matplotlib.pyplot as plt
S = np.loadtxt("spectrum.dat")
E = np.loadtxt("../helium/eigenvalues_2000_2_5.dat")[:, 2]
Ip, omega, Emax = -E.min(), 1.5, E.max()
Es = S[:, 0]

fig, ax = plt.subplots(2, 1, figsize=(7, 7), sharex=True)
panels = [("odd l:  1, 3 photons", (1, 3), (1, 3)),
          ("even l:  2, 4 photons", (0, 2, 4), (2, 4))]
for a, (title, ls, photons) in zip(ax, panels):
    for l in ls:
        a.semilogy(Es, S[:, 2 + l], lw=0.8, label=f"l = {l}")
    for n in photons:
        a.axvline(n*omega - Ip, color="k", ls="--", lw=0.6)   # expected peaks
    a.axvline(Emax, color="r", ls=":", lw=0.8)                 # basis cutoff
    a.set_title(title); a.set_ylabel("p(E)"); a.legend(loc="upper right")
ax[1].set_xlabel("E [a.u.]"); ax[1].set_xlim(0, 2.5)
plt.tight_layout(); plt.savefig("spectrum_parity.png", dpi=150)
