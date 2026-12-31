"""Figures and a finite check for the count of gap windows.

For a finite union T of intervals in [0,D] the program computes the average
over T of N(x) = number of gaps G with dist(x,G) <= (1/a-1)|G| and compares
it with (2/a) log(D/|T|).
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.size": 9, "font.family": "serif", "mathtext.fontset": "cm"})


def average_count(iv, a):
    """iv: sorted array of disjoint closed intervals [l,r]."""
    l, r = iv[:, 0], iv[:, 1]
    cum = np.concatenate([[0], np.cumsum(r - l)])

    def mass(x):
        i = np.searchsorted(l, x, side="right") - 1
        i = np.maximum(i, 0)
        return cum[i] + np.clip(x - l[i], 0, r[i] - l[i])

    gl, gr = r[:-1], l[1:]
    w = (1/a - 1)*(gr - gl)
    total = np.sum(mass(gl) - mass(gl - w) + mass(gr + w) - mass(gr))
    return total/cum[-1], cum[-1]


def periodic(a, k, n):
    """n generations, k components per interval, gaps a p/2 for period p."""
    iv = np.array([[0.0, 1.0]])
    for _ in range(n):
        length = iv[0, 1] - iv[0, 0]
        p = length/(k - a/2)
        st = (iv[:, :1] + p*np.arange(k)[None, :]).ravel()
        iv = np.stack([st, st + p*(1 - a/2)], 1)
    return iv


def middle(a, n):
    iv = np.array([[0.0, 1.0]])
    for _ in range(n):
        d = (1 - a)/2*(iv[:, 1] - iv[:, 0])
        iv = np.stack([np.stack([iv[:, 0], iv[:, 0] + d], 1),
                       np.stack([iv[:, 1] - d, iv[:, 1]], 1)], 1).reshape(-1, 2)
    return iv


def random_set(rng, cells, q):
    keep = rng.random(cells) > q
    keep[0] = keep[-1] = True
    e = np.diff(np.concatenate([[0], keep.astype(int), [0]]))
    return np.stack([np.where(e == 1)[0], np.where(e == -1)[0]], 1)/cells


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    print("family       a      |T|     average N   (2/a)log(D/|T|)  quotient")
    for a in (0.5, 0.2, 0.1, 0.05, 0.02):
        fam = [("middle", middle(a, 12)), ("periodic", periodic(a, 40, 3)),
               ("random.05", random_set(rng, 20000, 0.05)), ("random.5", random_set(rng, 20000, 0.5))]
        for name, iv in fam:
            av, m = average_count(iv, a)
            b = 2/a*np.log((iv[-1, 1] - iv[0, 0])/m)
            print(f"{name:10s} {a:5.2f} {m:9.5f} {av:12.4f} {b:14.4f} {av/b:10.4f}")
            if not av <= b:
                raise SystemExit("check failed: %s a=%s average %r exceeds bound %r" % (name, a, av, b))

    os.makedirs("figures", exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.6, 1.25))
    for x0, x1 in ((0, 4.3), (5.0, 10)):
        ax.plot([x0, x1], [0, 0], "k-", lw=3, solid_capstyle="butt")
    ax.annotate("", (1.2, 0.55), (4.3, 0.55), arrowprops=dict(arrowstyle="<->", lw=0.7))
    ax.annotate("", (5.0, 0.55), (8.1, 0.55), arrowprops=dict(arrowstyle="<->", lw=0.7))
    ax.text(2.75, 0.68, r"$(\frac{1}{a}-1)|G|$", ha="center"); ax.text(6.55, 0.68, r"$(\frac{1}{a}-1)|G|$", ha="center")
    ax.text(4.65, 0.1, r"$G$", ha="center")
    ax.text(2.75, -0.55, r"$W_G^-$", ha="center"); ax.text(6.55, -0.55, r"$W_G^+$", ha="center")
    ax.set_ylim(-0.7, 1.35); ax.axis("off")
    fig.tight_layout(); fig.savefig("figures/window.pdf"); plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.6, 1.5))
    P, g = 2.0, 0.12
    rows = [("all", 2, [(0, P-g)]*5), ("trimmed", 1, None), ("alternate", 0, None)]
    for i in range(5):
        ax.plot([i*P, i*P+P-g], [2, 2], "k-", lw=3, solid_capstyle="butt")
        ax.plot([i*P+0.5, i*P+P-g-0.5+g], [1, 1], "k-", lw=3, solid_capstyle="butt")
        if i % 2 == 0:
            ax.plot([i*P, i*P+P-g], [0, 0], "k-", lw=3, solid_capstyle="butt")
    for y, s in ((2, r"$T$"), (1, "trimmed"), (0, "alternate")):
        ax.text(-0.25, y, s, ha="right", va="center")
    ax.set_xlim(-2.2, 10.1); ax.set_ylim(-0.5, 2.5); ax.axis("off")
    fig.tight_layout(); fig.savefig("figures/periodic.pdf"); plt.close(fig)

    a = np.linspace(0.005, 0.5, 300)
    fig, ax = plt.subplots(figsize=(4.6, 2.5))
    ax.plot(a, a*(2*np.log(2)/a), "k-", lw=1.2, label="upper bound")
    ax.plot(a, a*(np.log(2)/(-np.log(1 - a/2)) - 1), "k--", lw=1.0, label="periodic gaps")
    ax.plot(a, a*(np.log(2)/(-np.log(1 - a))), "k:", lw=1.2, label="middle gaps")
    ax.set_xlabel(r"$a$"); ax.set_ylabel(r"$a\,\beta$"); ax.set_ylim(0, 1.6)
    ax.legend(frameon=False, loc="lower left")
    fig.tight_layout(); fig.savefig("figures/exponent.pdf"); plt.close(fig)
