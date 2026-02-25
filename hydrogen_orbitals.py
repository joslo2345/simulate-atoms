"""
hydrogen_orbitals.py
====================
Python port of kavan010/Atoms - Hydrogen Quantum Orbital Visualizer

Visualizes hydrogen electron orbitals by Monte Carlo sampling of the
wavefunction probability density |ψ(n,l,m)|².

Usage:
    python hydrogen_orbitals.py                      # default: n=2,l=1,m=0
    python hydrogen_orbitals.py --n 3 --l 2 --m 1
    python hydrogen_orbitals.py --n 4 --l 3 --m 2 --points 200000
    python hydrogen_orbitals.py --mode 2d            # XZ cross-section
    python hydrogen_orbitals.py --mode grid          # panel of common orbitals
    python hydrogen_orbitals.py --save output.png    # save instead of showing

Requirements:
    pip install numpy scipy matplotlib
"""

import argparse
import numpy as np
from scipy.special import genlaguerre, sph_harm_y, factorial
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


# ── Glowing colormap ──────────────────────────────────────────────────────────
# Black void -> deep blue -> electric cyan -> white-hot core

_GLOW_STOPS = [
    (0.00, (0.00, 0.00, 0.00, 0.00)),  # transparent void
    (0.15, (0.00, 0.05, 0.30, 0.30)),  # deep space blue
    (0.35, (0.00, 0.30, 0.85, 0.60)),  # electric blue
    (0.55, (0.00, 0.80, 1.00, 0.75)),  # cyan
    (0.75, (0.50, 1.00, 1.00, 0.85)),  # bright cyan-white
    (0.90, (1.00, 1.00, 0.85, 0.92)),  # warm white
    (1.00, (1.00, 1.00, 1.00, 1.00)),  # pure white core
]
GLOW_CMAP = LinearSegmentedColormap.from_list(
    "glow",
    [(pos, rgba) for pos, rgba in _GLOW_STOPS],
    N=512,
)


# ── Wavefunction ──────────────────────────────────────────────────────────────

def radial_wavefunction(n, l, r):
    """Hydrogen radial wavefunction R_{n,l}(r) in atomic units (a0=1)."""
    rho  = 2.0 * r / n
    norm = np.sqrt(
        (2.0 / n) ** 3
        * factorial(n - l - 1, exact=True)
        / (2.0 * n * factorial(n + l, exact=True) ** 3)
    )
    L = genlaguerre(n - l - 1, 2 * l + 1)(rho)
    return norm * np.exp(-rho / 2.0) * rho ** l * L


def prob_density(n, l, m, r, theta, phi):
    """Probability density |psi|^2 * r^2 * sin(theta) (full volume element)."""
    R = radial_wavefunction(n, l, r)
    Y = sph_harm_y(l, m, theta, phi)   # scipy: (l, m, theta_polar, phi_azimuthal)
    return np.abs(R * Y) ** 2 * r ** 2 * np.sin(theta)


def r_max(n):
    """Radial bound that covers >99.9% of the probability cloud."""
    return n * n * (n + 1) * 5.0


# ── Monte Carlo sampler ───────────────────────────────────────────────────────

def sample_orbital(n, l, m, n_points=80_000, seed=42):
    """
    Rejection-sample spherical coords from |psi_{n,l,m}|^2 * r^2 * sin(theta).
    Returns Cartesian (x, y, z) array of shape (n_points, 3).
    """
    rng = np.random.default_rng(seed)
    R   = r_max(n)

    # Coarse grid to find density envelope
    r_t  = np.linspace(0.01, R, 300)
    th_t = np.linspace(0.01, np.pi - 0.01, 150)
    rr, tt = np.meshgrid(r_t, th_t)
    pp    = np.full_like(rr, np.pi / 3)
    p_max = prob_density(n, l, m, rr, tt, pp).max() * 1.3

    accepted, total = [], 0
    BATCH = 500_000

    while total < n_points:
        r_s  = rng.uniform(0, R, BATCH)
        th_s = rng.uniform(0.001, np.pi - 0.001, BATCH)
        ph_s = rng.uniform(0, 2 * np.pi, BATCH)

        d    = prob_density(n, l, m, r_s, th_s, ph_s)
        mask = rng.uniform(0, p_max, BATCH) < d

        x = r_s[mask] * np.sin(th_s[mask]) * np.cos(ph_s[mask])
        y = r_s[mask] * np.sin(th_s[mask]) * np.sin(ph_s[mask])
        z = r_s[mask] * np.cos(th_s[mask])

        accepted.append(np.column_stack([x, y, z]))
        total += int(mask.sum())

    return np.vstack(accepted)[:n_points]


# ── Color mapping ─────────────────────────────────────────────────────────────

def glow_colors(pts, bins=70):
    """
    Map each point to a glow colour based on local point density.
    Dense core -> white-hot; sparse outer shell -> dim blue haze.
    """
    hist, edges = np.histogramdd(pts, bins=bins)
    idx = []
    for dim in range(3):
        lo, hi = edges[dim][0], edges[dim][-1]
        i = ((pts[:, dim] - lo) / (hi - lo + 1e-12) * bins).astype(int)
        idx.append(np.clip(i, 0, bins - 1))
    d = hist[idx[0], idx[1], idx[2]]
    d_norm = np.log1p(d)
    d_norm = (d_norm - d_norm.min()) / (d_norm.max() - d_norm.min() + 1e-12)
    d_norm = d_norm ** 0.5   # gamma: pushes mid-density into brighter region
    return GLOW_CMAP(d_norm)


# ── Plot modes ────────────────────────────────────────────────────────────────

def _style_3d_ax(ax):
    ax.set_facecolor("black")
    for pane in [ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane]:
        pane.fill = False
        pane.set_edgecolor("none")
    ax.grid(False)
    ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])


def plot_3d(n, l, m, n_points=80_000, savefile=None):
    print(f"Sampling {n_points:,} points for orbital ({n},{l},{m}) ...")
    pts    = sample_orbital(n, l, m, n_points)
    colors = glow_colors(pts)

    # Draw dim points first so bright core renders on top
    order = np.argsort(colors[:, 3])

    fig = plt.figure(figsize=(8, 7), facecolor="black")
    ax  = fig.add_subplot(111, projection="3d", facecolor="black")
    ax.scatter(pts[order, 0], pts[order, 1], pts[order, 2],
               c=colors[order], s=2.0, linewidths=0, rasterized=True)

    lim = np.percentile(np.abs(pts), 99) * 1.1
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(-lim, lim)
    _style_3d_ax(ax)
    ax.set_title(f"Hydrogen Orbital  n={n}  l={l}  m={m}",
                 color="#88ccff", fontsize=14, pad=10)
    plt.tight_layout()
    _show_or_save(savefile)


def plot_2d(n, l, m, n_points=80_000, savefile=None):
    print(f"Sampling for 2D cross-section ({n},{l},{m}) ...")
    pts  = sample_orbital(n, l, m, n_points * 4)
    band = r_max(n) * 0.06
    mask = np.abs(pts[:, 1]) < band
    pts2 = pts[mask][:n_points]
    print(f"  {len(pts2):,} points in slice")

    fig, ax = plt.subplots(figsize=(7, 7), facecolor="black")
    ax.set_facecolor("black")

    if len(pts2) > 10:
        dummy  = np.column_stack([pts2[:, 0], pts2[:, 2], np.zeros(len(pts2))])
        colors = glow_colors(dummy)
        order  = np.argsort(colors[:, 3])
        ax.scatter(pts2[order, 0], pts2[order, 2], c=colors[order],
                   s=1.5, linewidths=0, rasterized=True)

    lim = np.percentile(np.abs(pts2[:, [0, 2]]), 99) * 1.1
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
    ax.set_aspect("equal"); ax.axis("off")
    ax.set_title(f"Orbital ({n},{l},{m}) — XZ cross-section",
                 color="#88ccff", fontsize=13)
    plt.tight_layout()
    _show_or_save(savefile)


def plot_grid(n_points_each=60_000, savefile=None):
    orbitals = [
        (1, 0, 0),
        (2, 0, 0), (2, 1, 0), (2, 1, 1),
        (3, 0, 0), (3, 1, 0), (3, 2, 0), (3, 2, 1),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    fig.patch.set_facecolor("black")
    fig.suptitle("Hydrogen Electron Orbitals", color="#88ccff", fontsize=16)

    for ax, (n, l, m) in zip(axes.flat, orbitals):
        ax.set_facecolor("black")
        print(f"  Sampling ({n},{l},{m}) ...")
        pts  = sample_orbital(n, l, m, n_points_each * 3)
        band = r_max(n) * 0.07
        mask = np.abs(pts[:, 1]) < band
        pts2 = pts[mask][:n_points_each]

        if len(pts2) > 10:
            dummy  = np.column_stack([pts2[:, 0], pts2[:, 2], np.zeros(len(pts2))])
            colors = glow_colors(dummy)
            order  = np.argsort(colors[:, 3])
            ax.scatter(pts2[order, 0], pts2[order, 2], c=colors[order],
                       s=0.8, linewidths=0, rasterized=True)

        if len(pts2) > 0:
            lim = np.percentile(np.abs(pts2[:, [0, 2]]), 99) * 1.1
            ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim)
        ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(f"n={n}, l={l}, m={m}", color="#88ccff", fontsize=9)

    plt.tight_layout()
    _show_or_save(savefile)


def _show_or_save(savefile):
    if savefile:
        plt.savefig(savefile, dpi=150, bbox_inches="tight", facecolor="black")
        print(f"Saved to {savefile}")
    else:
        plt.show()
    plt.close()


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Hydrogen Quantum Orbital Visualizer (Python port of kavan010/Atoms)"
    )
    parser.add_argument("--n",      type=int, default=2)
    parser.add_argument("--l",      type=int, default=1)
    parser.add_argument("--m",      type=int, default=0)
    parser.add_argument("--points", type=int, default=80_000)
    parser.add_argument("--mode",   choices=["3d", "2d", "grid"], default="3d")
    parser.add_argument("--save",   type=str, default=None,
                        help="Save to file (e.g. orbital.png) instead of displaying")
    args = parser.parse_args()

    n, l, m = args.n, args.l, args.m
    if l >= n:
        parser.error(f"l must be < n  (got l={l}, n={n})")
    if abs(m) > l:
        parser.error(f"|m| must be <= l  (got m={m}, l={l})")

    if args.mode == "3d":
        plot_3d(n, l, m, args.points, args.save)
    elif args.mode == "2d":
        plot_2d(n, l, m, args.points, args.save)
    elif args.mode == "grid":
        plot_grid(args.points, args.save)


if __name__ == "__main__":
    main()
