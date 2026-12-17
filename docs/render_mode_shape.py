#!/usr/bin/env python3
"""Render a CalculiX mode shape (C3D10 mesh) as a still PNG and an animated GIF.

Usage:  python3 render_mode_shape.py JOB.inp JOB.frd OUT_PREFIX [--mode 1] [--title "..."]
Needs a .frd written with *NODE FILE / U inside the *FREQUENCY step.
Writes OUT_PREFIX_geometry.png, OUT_PREFIX_mode{N}.png and OUT_PREFIX_mode{N}.gif.
"""
import argparse
import re
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import animation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection


def read_inp(path):
    nodes, tets, fixed, sec = {}, [], set(), None
    for line in open(path):
        if line.startswith("**"):
            continue
        if line.startswith("*"):
            u = line.upper()
            sec = ("node" if u.startswith("*NODE") and "FILE" not in u and "PRINT" not in u else
                   "tet" if u.startswith("*ELEMENT") and "C3D10" in u else
                   "fixed" if u.startswith("*NSET") and "NSET=FIXED" in u.replace(" ", "") else None)
            continue
        p = [x for x in line.replace(",", " ").split()]
        if not p:
            continue
        if sec == "node":
            nodes[int(p[0])] = tuple(map(float, p[1:4]))
        elif sec == "tet":
            tets.append([int(x) for x in p[1:5]])          # corner nodes only, for drawing
        elif sec == "fixed":
            fixed.update(int(x) for x in p)
    return nodes, tets, fixed


def read_frd_modes(path):
    """Return list of (freq_hz, {node: (ux,uy,uz)}) in file order."""
    modes, cur, freq = [], None, None
    for line in open(path):
        if line.startswith("    1PSTEP"):
            pass
        m = re.match(r"\s+100CL\s+\d+\s+([0-9.Ee+-]+)", line)
        if m:
            freq = float(m.group(1))
        if line.startswith(" -4  DISP"):
            cur = {}
            modes.append((freq, cur))
            continue
        if cur is not None:
            if line.startswith(" -3"):
                cur = None
            elif line.startswith(" -1"):
                n = int(line[3:13]); v = line[13:]
                cur[n] = tuple(float(v[i:i + 12]) for i in (0, 12, 24))
    return modes


def accessory_from_inp(path):
    """CG and reference node of the lumped accessory, if present (written by pipeline.py)."""
    txt = open(path).read()
    m = re.search(r"\*RIGID BODY, NSET=RBN, REF NODE=(\d+), ROT NODE=(\d+)", txt)
    if not m:
        return None
    ref, rot = int(m.group(1)), int(m.group(2))
    m2 = re.search(r"\n%d,\s*([-0-9.eE+]+),\s*([-0-9.eE+]+),\s*([-0-9.eE+]+)" % ref, txt)
    blk = txt.split("*NSET, NSET=RBN", 1)[1].split("*", 1)[0]
    rbn = [int(x) for x in blk.replace(",", " ").split()[0:]]
    return ref, rot, np.array([float(m2.group(i)) for i in (1, 2, 3)]), rbn


def fit_rigid(nodes, U, ids, cg):
    """Least-squares rigid motion (u0, theta) of the tied patch: u_i = u0 + theta x (p_i - cg)."""
    P = np.array([nodes[n] for n in ids if n in U]) - cg
    D = np.array([U[n] for n in ids if n in U])
    A = np.zeros((3 * len(P), 6)); b = D.reshape(-1)
    for k, (x, y, z) in enumerate(P):
        A[3*k:3*k+3, :3] = np.eye(3)
        A[3*k:3*k+3, 3:] = [[0, z, -y], [-z, 0, x], [y, -x, 0]]   # theta x r
    sol = np.linalg.lstsq(A, b, rcond=None)[0]
    return sol[:3], sol[3:]


def cylinder_tris(cg, r=35.0, half_len=35.0, n=28):
    """Generic stand-in shape for the accessory (axis along x). Visual only."""
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    ring = lambda x: np.c_[np.full(n, x), r * np.cos(th), r * np.sin(th)] + cg * [0, 1, 1] + [cg[0], 0, 0]
    a, b = ring(-half_len), ring(half_len)
    tris = []
    for i in range(n):
        j = (i + 1) % n
        tris += [[a[i], a[j], b[i]], [a[j], b[j], b[i]]]
        tris += [[cg + [-half_len, 0, 0], a[i], a[j]], [cg + [half_len, 0, 0], b[j], b[i]]]
    return np.array(tris)


def surface_tris(tets):
    faces = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
    cnt, keep = Counter(), {}
    for t in tets:
        for f in faces:
            tri = tuple(t[i] for i in f)
            k = tuple(sorted(tri)); cnt[k] += 1; keep[k] = tri
    return [keep[k] for k, c in cnt.items() if c == 1]


def setup_ax(fig, lims):
    ax = fig.add_subplot(111, projection="3d")
    ax.set_box_aspect(lims[1] - lims[0])
    ax.view_init(elev=24, azim=-50)
    ax.set_position([-0.1, -0.2, 1.2, 1.08])
    ax.set_axis_off()
    return ax


def draw(ax, X, tris, colors, edge=None, extra=None, lims=None):
    pc = Poly3DCollection(X[tris], facecolors=colors, edgecolors=edge or "none", linewidths=0.05)
    ax.add_collection3d(pc)
    if extra is not None:
        ax.add_collection3d(Poly3DCollection(extra, facecolors=(0.95, 0.6, 0.2, 0.22), edgecolors="none"))
    lo, hi = lims if lims is not None else (X.min(0), X.max(0))
    ax.set_xlim(lo[0], hi[0]); ax.set_ylim(lo[1], hi[1]); ax.set_zlim(lo[2], hi[2])
    return pc


def shade(X, tris, base_rgb, scalar=None, cmap=None, vmax=None):
    v = X[tris]
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    light = np.array([-0.4, -0.6, 0.7]); light /= np.linalg.norm(light)
    k = 0.55 + 0.45 * np.abs(n @ light)
    if scalar is None:
        rgb = np.tile(base_rgb, (len(tris), 1))
    else:
        rgb = cmap(np.clip(scalar / vmax, 0, 1))[:, :3]
    return np.clip(rgb * k[:, None], 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inp"); ap.add_argument("frd"); ap.add_argument("out")
    ap.add_argument("--mode", type=int, default=1)
    ap.add_argument("--title", default="")
    a = ap.parse_args()

    nodes, tets, fixed = read_inp(a.inp)
    tris_n = surface_tris(tets)
    ids = sorted({n for t in tris_n for n in t})
    idx = {n: i for i, n in enumerate(ids)}
    X0 = np.array([nodes[n] for n in ids])
    tris = np.array([[idx[n] for n in t] for t in tris_n])

    modes = read_frd_modes(a.frd)
    freq, U = modes[a.mode - 1]
    D = np.array([U.get(n, (0, 0, 0)) for n in ids])
    mag = np.linalg.norm(D, axis=1)
    scale = 0.12 * np.ptp(X0, axis=0).max() / mag.max()
    face_mag = mag[tris].mean(1)
    cmap = plt.get_cmap("viridis")
    acc = accessory_from_inp(a.inp)
    acc_tris, acc_disp = None, None
    if acc:
        ref, rot, cg, rbn = acc
        acc_tris = cylinder_tris(cg)
        u_ref, theta = fit_rigid(nodes, U, rbn, cg)   # .frd holds mesh nodes only
        # rigid-body motion (small rotation): u(p) = u_ref + theta x (p - cg)
        acc_disp = u_ref + np.cross(theta, acc_tris - cg)
        lims = (np.minimum(X0.min(0), acc_tris.reshape(-1, 3).min(0)), np.maximum(X0.max(0), acc_tris.reshape(-1, 3).max(0)))
    else:
        lims = (X0.min(0), X0.max(0))
    pad = 0.08 * (lims[1] - lims[0]); lims = (lims[0] - pad, lims[1] + pad)

    # geometry still
    fig = plt.figure(figsize=(6.4, 4.8), dpi=120)
    ax = setup_ax(fig, lims)
    fix = np.array([n in fixed for n in ids])
    col = shade(X0, tris, np.array([0.72, 0.75, 0.80]))
    col[fix[tris].all(1)] = [0.85, 0.25, 0.2]
    draw(ax, X0, tris, col, extra=acc_tris, lims=lims)
    fig.suptitle("Bracket (grey), fixed bolt bores (red)" + (", lumped accessory (orange, schematic)" if acc else ""), fontsize=9)
    fig.savefig(f"{a.out}_geometry.png", bbox_inches="tight", facecolor="white"); plt.close(fig)

    # mode still (max deflection)
    title = a.title or f"Mode {a.mode}: {freq:.1f} Hz"
    fig = plt.figure(figsize=(6.4, 4.8), dpi=120)
    ax = setup_ax(fig, lims)
    draw(ax, X0 + D * scale, tris, shade(X0 + D * scale, tris, None, face_mag, cmap, mag.max()),
         extra=None if acc_tris is None else acc_tris + acc_disp * scale, lims=lims)
    fig.suptitle(title + "\n(deflection exaggerated; colour = how far each point moves)", fontsize=10, y=0.97)
    fig.savefig(f"{a.out}_mode{a.mode}.png", bbox_inches="tight", facecolor="white"); plt.close(fig)

    # animation
    fig = plt.figure(figsize=(6.4, 4.4), dpi=100)
    ax = setup_ax(fig, lims)
    frames = 24
    def frame(i):
        ax.collections.clear() if hasattr(ax.collections, "clear") else [c.remove() for c in list(ax.collections)]
        s = np.cos(2 * np.pi * i / frames)
        X = X0 + D * scale * s
        draw(ax, X, tris, shade(X, tris, None, face_mag, cmap, mag.max()),
             extra=None if acc_tris is None else acc_tris + acc_disp * scale * s, lims=lims)
        fig.suptitle(title + "\n(motion exaggerated; colour = how far each point moves)", fontsize=10, y=0.97)
        return []
    anim = animation.FuncAnimation(fig, frame, frames=frames, blit=False)
    anim.save(f"{a.out}_mode{a.mode}.gif", writer=animation.PillowWriter(fps=12))
    plt.close(fig)
    print(f"mode {a.mode}: {freq:.2f} Hz | {len(tris)} surface triangles | wrote {a.out}_*.png/.gif")


if __name__ == "__main__":
    main()
