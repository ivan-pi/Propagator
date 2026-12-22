import numpy as np, matplotlib.pyplot as plt
P = np.loadtxt("populations.dat"); S = np.loadtxt("spectrum.dat")
fig, ax = plt.subplots(3, 1, figsize=(7, 9))

ax[0].plot(P[:,0], P[:,1]); ax[0].set_ylabel("A(t)")
ax[1].plot(P[:,0], P[:,2], label="ground"); ax[1].plot(P[:,0], P[:,3], label="bound")
ax[1].plot(P[:,0], P[:,4], label="ion"); ax[1].set_yscale("log"); ax[1].legend()
ax[1].set_xlabel("t [fs]")
ax[2].semilogy(S[:,0], S[:,1], "k", label="total")
for l in range(5): ax[2].semilogy(S[:,0], S[:,2+l], lw=0.8, label=f"l={l}")
ax[2].set_xlabel("E [a.u.]"); ax[2].set_ylabel("p(E)"); ax[2].legend(ncol=3)
plt.tight_layout(); plt.savefig("tdse.png", dpi=150)

