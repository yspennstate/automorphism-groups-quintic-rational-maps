"""Compute Figure 1 (julia_grid.png) from the ten maps of Table 1.

Dark pixels are hit by random backward orbits: choosing one of the five preimages
of a degree-five map uniformly at each step gives points distributed, in the limit,
by the measure of maximal entropy, whose support is the Julia set. Every other
pixel is shaded by the number of forward iterates of its centre taken until the
orbit comes within chordal distance 0.002 of one of the six points preceding it.
Needs numpy only.

Usage: python julia_sets.py [output.png]
"""
import struct
import sys
import zlib

import numpy as np

SEED = 20261223
WALKERS, BURN, STEPS = 4000, 40, 110
SIZE, NMAX, GAP = 400, 90, 12  # pixels per panel side, iterate limit, white gap
# half-widths of the squares in z, and the panels whose thin Julia sets are widened
HALF = {"C1": 2.1, "C2": 2.1, "C3": 3.0}
DEFAULT_HALF = 1.8
WIDEN = {"C4", "C5", "D2", "D3", "D4", "D6"}

# (name, P, Q) with coefficients from degree 5 down to degree 0 and f = P/Q.
W0 = np.array([1, 0, -5, 0, 4, 0], float)  # z(z^2-1)(z^2-4)


def over(q):
    """f = z + W0/q for a polynomial q of degree at most 4."""
    q = np.array([0] * (6 - len(q)) + list(q), float)
    zq = np.append(q[1:], 0.0)
    return zq + W0, q


MAPS = [
    ("C1", *over([1, 0, 0, 1, 1])),
    ("C2", *over([1, 0, 0, 0, 1])),
    ("C3", [0, 0, 5, 0, 0, -3], [1, 0, 0, 1, 0, 0]),
    ("C4", [2, 0, 0, 0, 1, 0], [0, 1, 0, 0, 0, 3]),
    ("C5", [0, 0, 0, 0, 1, 0], [1, 0, 0, 0, 0, 2]),
    ("D2", [2, 0, 1, 0, 1, 0], [0, 1, 0, 1, 0, 2]),
    ("D3", [0, 0, 1, 0, 0, 2], [2, 0, 0, 1, 0, 0]),
    ("D4", [2, 0, 0, 0, 1, 0], [0, 1, 0, 0, 0, 2]),
    ("D6", [0, 0, 0, 0, 0, 1], [1, 0, 0, 0, 0, 0]),
    ("S4", [1, 0, 0, 0, -5, 0], [0, -5, 0, 0, 0, 1]),
]


def backward(P, Q, half, rng):
    """Histogram of backward-orbit points in the square of half-width half."""
    P, Q = np.array(P, complex), np.array(Q, complex)
    w = (rng.standard_normal(WALKERS) + 1j * rng.standard_normal(WALKERS))
    hist = np.zeros((SIZE, SIZE))
    rows = np.arange(WALKERS)
    comp = np.zeros((WALKERS, 5, 5), complex)
    comp[:, 1:, :-1] = np.eye(4)
    for step in range(BURN + STEPS):
        # Solve P(z) - w Q(z) = 0, scaled so the coefficients stay bounded.
        big = np.abs(w) > 1
        u = np.where(big, 1.0, w)
        v = np.where(big, 1.0 / np.where(big, w, 1.0), 1.0)
        c = v[:, None] * P[None, :] - u[:, None] * Q[None, :]
        lead = c[:, 0]
        lead = np.where(np.abs(lead) < 1e-12, 1e-12, lead)
        comp[:, 0, :] = -c[:, 1:] / lead[:, None]
        roots = np.linalg.eigvals(comp)
        w = roots[rows, rng.integers(0, 5, WALKERS)]
        if step >= BURN:
            x = np.floor((w.real + half) / (2 * half) * SIZE)
            y = np.floor((half - w.imag) / (2 * half) * SIZE)
            ok = (x >= 0) & (x < SIZE) & (y >= 0) & (y < SIZE)
            np.add.at(hist, (y[ok].astype(int), x[ok].astype(int)), 1)
    return hist


def shade(P, Q, half):
    """Iterate at which each pixel centre's orbit nearly repeats (0 if it does not)."""
    y, x = np.mgrid[0:SIZE, 0:SIZE]
    z = ((x + 0.5) / SIZE * 2 * half - half + 1j * (half - (y + 0.5) / SIZE * 2 * half)).ravel()
    X, Y = z.copy(), np.ones_like(z)
    s = np.maximum(np.abs(X), 1.0)
    X, Y = X / s, Y / s
    past = []
    time = np.zeros(z.size, np.int16)
    for n in range(1, NMAX + 1):
        xp = [X ** k for k in range(6)]
        yp = [Y ** k for k in range(6)]
        U = sum(c * xp[5 - i] * yp[i] for i, c in enumerate(P) if c)
        V = sum(c * xp[5 - i] * yp[i] for i, c in enumerate(Q) if c)
        s = np.maximum(np.abs(U), np.abs(V))
        past.append((X, Y))
        past = past[-6:]
        X, Y = U / s, V / s
        norm = np.hypot(np.abs(X), np.abs(Y))
        near = np.zeros(z.size, bool)
        for a, b in past:
            near |= np.abs(X * b - a * Y) < 2e-3 * norm * np.hypot(np.abs(a), np.abs(b))
        time[near & (time == 0)] = n
    return time.reshape(SIZE, SIZE)


def widen(v):
    """Replace every dark pixel by a 3 x 3 block, the darker colour on top."""
    out = v.copy()
    for level in (1, 2):
        m = np.pad(v == level, 1)
        grown = np.zeros_like(m)
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                grown |= np.roll(m, (dy, dx), (0, 1))
        out[grown[1:-1, 1:-1]] = level
    return out


# 0 white, 1-2 Julia set, 3-10 the eight repeating shades, 11 orbit that never settled
PALETTE = [(255, 255, 255), (36, 62, 120), (10, 16, 48),
           (240, 246, 252), (226, 238, 249), (210, 229, 245), (192, 218, 241),
           (173, 206, 236), (192, 218, 241), (210, 229, 245), (226, 238, 249), (90, 135, 190)]


def write_png(path, grid):
    """16-colour indexed PNG."""
    def chunk(kind, data):
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    height, width = grid.shape
    raw = b"".join(b"\x00" + ((row[0::2] << 4) | row[1::2]).astype(np.uint8).tobytes() for row in grid)
    with open(path, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n"
                + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 4, 3, 0, 0, 0))
                + chunk(b"PLTE", bytes(a for colour in PALETTE for a in colour))
                + chunk(b"IDAT", zlib.compress(raw, 9))
                + chunk(b"IEND", b""))


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "julia_grid.png"
    rng = np.random.default_rng(SEED)
    grid = np.zeros((2 * SIZE + GAP, 5 * SIZE + 4 * GAP), np.uint8)
    for i, (name, P, Q) in enumerate(MAPS):
        half = HALF.get(name, DEFAULT_HALF)
        hist = backward(P, Q, half, rng)
        time = shade(P, Q, half)
        panel = np.where(time > 0, 3 + (time % 8), 11).astype(np.uint8)
        top = np.percentile(hist[hist > 0], 90.0)
        panel[hist > 0] = 1
        panel[hist >= max(2, top / 6)] = 2
        if name in WIDEN:
            panel = widen(panel)
        r, c = divmod(i, 5)
        grid[r * (SIZE + GAP):r * (SIZE + GAP) + SIZE, c * (SIZE + GAP):c * (SIZE + GAP) + SIZE] = panel
        print(name, int(hist.sum()), "points in square,", int((time == 0).sum()), "pixels unsettled", flush=True)
    write_png(out, grid)
