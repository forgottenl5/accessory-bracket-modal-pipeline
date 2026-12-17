"""
Milestone 6, check 1: verify the lumped-mass machinery (rigid patch + point masses + inertia) on a case with
a known answer: the Milestone 1 cantilever (200 x 10 x 5 mm) with a rigid mass at its free end.

Reference (Rayleigh, static tip-load shape; accurate to ~1% for a tip-dominated cantilever):
    f = 1/(2 pi) * sqrt( 3EI/L^3 / ( M (1 + 1.5 d/L)^2 + (33/140) m_b + Iyy (1.5/L)^2 ) )
  M = tip mass, d = CG offset beyond the free end along the beam axis, Iyy = accessory rotary inertia about
  the bending axis, m_b = beam mass.

Case A: CG on the end face (d = 0).   Case B: CG 40 mm beyond the end (d = 40 mm, exercises offset + inertia).
Pass = within 2%.   Usage: python3 verify_tip_mass.py
"""
import math
import sys
from pathlib import Path

import pipeline as pl

L, B, H = 200.0, 10.0, 5.0
WORK = Path("runs_tip_mass")
TOL = 2.0


def rayleigh_hz(M_t, d, Iyy, mb_t):
    I = B * H ** 3 / 12.0
    k = 3 * pl.E_MPA * I / L ** 3
    m_eff = M_t * (1 + 1.5 * d / L) ** 2 + (33 / 140) * mb_t + Iyy * (1.5 / L) ** 2
    return math.sqrt(k / m_eff) / (2 * math.pi)


def run(tag, h, M_kg, d, inertia):
    from build123d import Align, Box
    beam = Box(L, B, H, align=(Align.MIN, Align.CENTER, Align.CENTER))
    step = WORK / f"{tag}.step"
    pl.export_step(beam, step)
    acc = dict(mass_kg=M_kg, cg=(L + d, 0.0, 0.0), face_x=L, patch_center_yz=(0.0, 0.0), patch_r=6.0,
               inertia_tmm2=inertia, min_patch_nodes=8)
    info = pl.mesh_step_to_inp(step, WORK / f"{tag}.inp", h, [(-0.01, -B, -H, 0.01, B, H)], n_modes=3,
                               curvature=0, accessory=acc)
    pl.run_ccx(tag, WORK, verbose=True)
    return pl.parse_frequencies(WORK / f"{tag}.dat")[0][1], info


def main():
    WORK.mkdir(exist_ok=True)
    M_kg = 0.05
    M_t = M_kg * 1e-3
    mb_t = L * B * H * pl.RHO
    inertia = (4 * M_t, 4 * M_t, 4 * M_t)       # small, isotropic: 4 t.mm2 per tonne = r_gyr 2 mm
    # Case C uses a bigger inertia so the inertia path is actually tested
    inertia_big = (100 * M_t, 100 * M_t, 100 * M_t)  # r_gyr 10 mm
    print(f"Cantilever {L}x{B}x{H}, tip mass {M_kg*1000:.0f} g (beam {mb_t*1e6:.1f} g)\n")
    print(f"{'case':<34}{'h':>4}{'FEA [Hz]':>10}{'ref [Hz]':>10}{'err %':>8}")
    worst = 0.0
    for name, d, I in (("A: CG on end face", 0.0, inertia), ("B: CG 40 mm beyond end", 40.0, inertia),
                       ("C: CG 40 mm, inertia r_g=10 mm", 40.0, inertia_big)):
        for h in (3.0, 2.0):
            f, _ = run(f"tm_{name[0]}_{h:g}", h, M_kg, d, I)
            ref = rayleigh_hz(M_t, d, I[1], mb_t)
            e = 100 * (f - ref) / ref
            print(f"{name:<34}{h:4.0f}{f:10.3f}{ref:10.3f}{e:+8.2f}")
            if h == 2.0:
                worst = max(worst, abs(e))
    print(f"\nRESULT: worst |error| at h=2 mm = {worst:.2f}% (tolerance {TOL}%) -> {'PASS' if worst <= TOL else 'FAIL'}")
    sys.exit(0 if worst <= TOL else 1)


if __name__ == "__main__":
    try:
        main()
    except Exception as e:
        print("ERR:", repr(e))
        sys.exit(2)
