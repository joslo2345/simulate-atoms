# 🔬 Hydrogen Quantum Orbital Visualizer

A Python simulation that visualizes the quantum mechanical electron orbitals of the hydrogen atom using Monte Carlo sampling of the Schrödinger equation's probability density.

![Orbital n=2 l=1 m=0](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python) ![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## ✨ What it does

1. Takes the quantum numbers **(n, l, m)** that describe an orbital's shape
2. Solves the Schrödinger equation to compute the wavefunction **ψ(r, θ, φ)**
3. Monte Carlo rejection-samples thousands of electron positions from **|ψ|²**
4. Renders the cloud with a glowing colormap — bright white-hot core fading to deep electric blue at the edges

---

## 🎬 Inspiration

This project was inspired by:

- 📺 **YouTube Video:** [Visualizing Hydrogen Orbitals](https://youtu.be/OSAOh4L41Wg?si=FLQZbIOwYtnPlUN5)
- 💻 **Original C++ implementation:** [kavan010/Atoms](https://github.com/kavan010/Atoms) — real-time OpenGL renderer and raytracer in C++

This repo is a Python port of that work, making it accessible without needing to compile C++ or install OpenGL.

---

## 🖼️ Gallery

| n=1, l=0, m=0 (1s) | n=2, l=1, m=0 (2p) | n=3, l=2, m=0 (3d) |
|---|---|---|
| Spherical ground state | Dumbbell shape | Four-lobed cloverleaf |

---

## 📦 Installation

```bash
git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
cd YOUR_REPO
pip install numpy scipy matplotlib
```

---

## 🚀 Usage

```bash
# 3D scatter plot (default: n=2, l=1, m=0)
python hydrogen_orbitals.py

# Choose your own quantum numbers
python hydrogen_orbitals.py --n 3 --l 2 --m 1

# 2D cross-section (XZ plane)
python hydrogen_orbitals.py --n 3 --l 2 --m 0 --mode 2d

# Grid of 8 common orbitals
python hydrogen_orbitals.py --mode grid

# Save to file instead of showing
python hydrogen_orbitals.py --n 4 --l 3 --m 2 --save orbital.png

# More points = denser, sharper cloud (slower)
python hydrogen_orbitals.py --points 200000
```

### Quantum number rules
| Parameter | Meaning | Allowed values |
|-----------|---------|----------------|
| `n` | Principal (shell) | 1, 2, 3, … |
| `l` | Azimuthal (shape) | 0 ≤ l < n |
| `m` | Magnetic (orientation) | -l ≤ m ≤ l |

---

## ⚛️ How it works

The electron's position is described by the hydrogen wavefunction:

```
ψ(r, θ, φ) = R_{n,l}(r) · Y_l^m(θ, φ)
```

Where:
- **R_{n,l}(r)** is the radial wavefunction, computed using associated Laguerre polynomials
- **Y_l^m(θ, φ)** are the spherical harmonics

The probability of finding an electron at a position is **|ψ|² · r² · sin(θ)** (the volume element in spherical coordinates). Points are sampled from this distribution via **rejection sampling** — a simple Monte Carlo method — and then color-coded by local density to produce the glowing cloud effect.

---

## 🎨 Color scheme

The glow effect uses a custom colormap:

```
transparent void → deep blue → electric cyan → bright white core
```

Points are sorted by opacity before rendering so the bright dense core always appears on top of the dim outer haze — the same trick volumetric raytracers use.

---

## 📁 File structure

```
.
├── hydrogen_orbitals.py   # Main simulation and visualizer
└── README.md
```

---

## 🙏 Credits

- Original C++ renderer by [kavan010](https://github.com/kavan010/Atoms)
- Physics: the [Schrödinger equation](https://en.wikipedia.org/wiki/Schr%C3%B6dinger_equation) for the hydrogen atom
- Wavefunction implementation uses [SciPy](https://scipy.org/) special functions
