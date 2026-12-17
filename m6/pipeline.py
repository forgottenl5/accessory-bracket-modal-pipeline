"""
Milestone 3 core: parametric CAD (build123d) -> STEP -> Gmsh second-order tets -> CalculiX deck
-> ccx -> parsed frequency.  Reused by Milestone 4 (data factory).

Units everywhere: mm, N, tonne, s  (E in MPa, density in tonne/mm^3, mass in tonne; g for display).
"""
import math
import re
import subprocess
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------- material (A356-T6 starting values)
# NOT yet verified against a cited datasheet. Verify before publishing (project rule).
E_MPA, NU, RHO = 71000.0, 0.33, 2.67e-9

# ---------------------------------------------------------------- bracket geometry (fixed parts)
BASE_L, BASE_W = 120.0, 80.0        # base plate footprint (x, y)
FACE_T, FACE_H = 8.0, 60.0          # vertical mounting face thickness (x) and height (z)
HOLE_D = 10.0                       # bolt hole diameter
HOLE_X, HOLE_Y = 40.0, 28.0         # holes at (HOLE_X, +/-HOLE_Y)
RIB_X0, RIB_X1 = -BASE_L / 2, 50.0  # rib spans from inside the face to x = 50
# Parameter ranges (also used by Milestone 4 sampling)
# rib_h = rib height ABOVE the top of the base plate (so the rib can never vanish inside the base).
# Max total height = 12 + 40 = 52 mm < FACE_H = 60 mm.
RANGES = {"rib_t": (2.0, 12.0), "base_t": (4.0, 12.0), "rib_h": (5.0, 40.0)}

# ---------------------------------------------------------------- Milestone 6: lumped accessory (GENERIC, assumed values)
# A rigid mounting patch on the outboard (-x) face of the vertical plate is tied to a reference node at the
# accessory centre of gravity. NOT a real part: mass, CG offset and inertia are stated assumptions.
# Units: tonne, mm. 5 kg = 5e-3 tonne. Inertia = solid cylinder, r = 60 mm, L = 120 mm, axis along x.
ACCESSORY = dict(
    mass_kg=5.0,
    cg=(-BASE_L / 2 - 50.0, 0.0, 30.0),          # 50 mm outboard of the face, centred in y, z = 30 mm
    patch_center_yz=(0.0, 30.0), patch_r=25.0,   # circular mounting patch on the face x = -BASE_L/2
    inertia_tmm2=(0.5 * 5e-3 * 60.0 ** 2, 5e-3 * (3 * 60.0 ** 2 + 120.0 ** 2) / 12,
                  5e-3 * (3 * 60.0 ** 2 + 120.0 ** 2) / 12),
)


# ================================================================ CAD
def make_bracket(rib_t, base_t, rib_h):
    """Flat base plate (2 bolt holes) + vertical face at -x end + one central rib standing rib_h above the
    base plate. Returns a build123d Part."""
    from build123d import Align, Box, Cylinder, Pos
    for name, v in (("rib_t", rib_t), ("base_t", base_t), ("rib_h", rib_h)):
        lo, hi = RANGES[name]
        if not (lo <= v <= hi):
            raise ValueError(f"{name}={v} outside allowed range [{lo}, {hi}]")
    A = (Align.CENTER, Align.CENTER, Align.MIN)
    base = Box(BASE_L, BASE_W, base_t, align=A)
    face = Pos(-BASE_L / 2 + FACE_T / 2, 0, 0) * Box(FACE_T, BASE_W, FACE_H, align=A)
    rib = Pos((RIB_X0 + RIB_X1) / 2, 0, 0) * Box(RIB_X1 - RIB_X0, rib_t, base_t + rib_h, align=A)
    part = base + face + rib
    for sy in (-1, 1):
        part = part - Pos(HOLE_X, sy * HOLE_Y, -1.0) * Cylinder(HOLE_D / 2, base_t + 2.0, align=A)
    if len(part.solids()) != 1:
        raise RuntimeError(f"CAD produced {len(part.solids())} solids, expected 1")
    return part


def export_step(part, path):
    from build123d import export_step as _exp
    _exp(part, str(path))


def hole_boxes(base_t):
    """Bounding boxes that fully contain each bolt-hole bore surface (for Gmsh selection)."""
    r = HOLE_D / 2 + 0.01
    return [(HOLE_X - r, sy * HOLE_Y - r, -0.01, HOLE_X + r, sy * HOLE_Y + r, base_t + 0.01) for sy in (-1, 1)]


# ================================================================ mesh + deck
# Abaqus/CalculiX C3D10 mid-edge node k (0-based slot 4..9) sits on this corner pair:
ABAQUS_EDGES = [(0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3)]


def _edge_order_report(coords_by_tag, conn):
    """For each element and mid-edge slot, check the node is nearest to the midpoint of the corner pair
    the Abaqus ordering says it should be on. Returns fraction of (element, slot) pairs that match."""
    P = np.array([[coords_by_tag[t] for t in row] for row in conn])        # (ne, 10, 3)
    mids = np.stack([(P[:, a] + P[:, b]) / 2 for a, b in ABAQUS_EDGES], axis=1)   # (ne, 6, 3) expected
    actual = P[:, 4:10]                                                    # (ne, 6, 3)
    d = np.linalg.norm(actual[:, :, None, :] - mids[:, None, :, :], axis=3)  # (ne, slot, expected_pair)
    return float((d.argmin(axis=2) == np.arange(6)[None, :]).mean())


def mesh_step_to_inp(step_path, inp_path, h, fixed_boxes, n_modes=6, curvature=16, swap=True, optimize=True, ho_optimize=True, min_sj_allowed=0.1,
                     accessory=None, E=E_MPA, nu=NU, rho=RHO, quiet=True):
    """STEP -> second-order tet mesh -> CalculiX deck with nodes of the selected surfaces fixed (DOF 1-3).
    swap=True applies the Gmsh->Abaqus reorder of mid-edge slots 8 and 9. Returns an info dict."""
    import gmsh
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0 if quiet else 1)
        gmsh.model.add("part")
        gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
        gmsh.model.occ.importShapes(str(step_path))
        gmsh.model.occ.synchronize()

        vols = gmsh.model.getEntities(3)
        if len(vols) != 1:
            raise RuntimeError(f"expected 1 volume after STEP import, found {len(vols)}")
        volume_mm3 = gmsh.model.occ.getMass(3, vols[0][1])

        fixed_surfs = []
        for box in fixed_boxes:
            found = [t for d, t in gmsh.model.getEntitiesInBoundingBox(*box, 2)]
            if not found:
                raise RuntimeError(f"no surface found inside fixed-BC box {box}")
            fixed_surfs += found
        fixed_surfs = sorted(set(fixed_surfs))
        gmsh.model.addPhysicalGroup(2, fixed_surfs, name="FIXED_SURFACES")   # named group, as per project rules

        gmsh.option.setNumber("Mesh.MeshSizeMax", h)
        gmsh.option.setNumber("Mesh.MeshSizeMin", h / 10)
        if curvature:
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", curvature)   # elements per full circle (bore ~2 mm arcs at 16)
        gmsh.model.mesh.generate(3)
        if optimize:
            gmsh.model.mesh.optimize("Netgen")   # removes sliver tets (survey: min SICN 0.04 -> >=0.2)
        gmsh.model.mesh.setOrder(2)
        if ho_optimize:
            gmsh.model.mesh.optimize("HighOrderElastic")   # untangles curved elements at the bores

        etypes, etags, enodes = gmsh.model.mesh.getElements(3)
        if list(etypes) != [11]:
            raise RuntimeError(f"expected only 10-node tets (type 11), got element types {list(etypes)}")
        conn = np.array(enodes[0], dtype=np.int64).reshape(-1, 10)
        ntags, ncoords, _ = gmsh.model.mesh.getNodes()
        coords = {int(t): tuple(ncoords[3 * i:3 * i + 3]) for i, t in enumerate(ntags)}

        fixed_nodes = set()
        for s in fixed_surfs:
            nt, _, _ = gmsh.model.mesh.getNodes(2, s, includeBoundary=True)
            fixed_nodes.update(int(x) for x in nt)

        etl = list(map(int, etags[0]))
        min_quality = float(min(gmsh.model.mesh.getElementQualities(etl, "minSICN")))
        min_sj = float(min(gmsh.model.mesh.getElementQualities(etl, "minSJ")))
    finally:
        gmsh.finalize()

    if min_sj < min_sj_allowed:
        raise RuntimeError(f"mesh rejected: min scaled Jacobian {min_sj:.3f} < {min_sj_allowed} "
                           f"(inverted or badly curved second-order elements)")
    gmsh_order_match = _edge_order_report(coords, conn)          # raw Gmsh ordering vs Abaqus expectation
    if swap:
        conn = conn[:, [0, 1, 2, 3, 4, 5, 6, 7, 9, 8]]
    abaqus_order_match = _edge_order_report(coords, conn)         # what we actually write
    # signed tet volumes from corner nodes (all must be > 0)
    P = np.array([[coords[t] for t in row[:4]] for row in conn])
    vol6 = np.einsum("ij,ij->i", np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0]), P[:, 3] - P[:, 0])
    used = sorted(set(conn.ravel().tolist()))
    missing = fixed_nodes - set(used)
    fixed_nodes -= missing

    n_patch_nodes = 0
    with open(inp_path, "w") as f:
        f.write("** generated by pipeline.py (Gmsh C3D10)\n*NODE\n")
        for t in used:
            x, y, z = coords[t]
            f.write(f"{t}, {x:.8g}, {y:.8g}, {z:.8g}\n")
        f.write("*ELEMENT, TYPE=C3D10, ELSET=EALL\n")
        for i, row in enumerate(conn, start=1):
            f.write(f"{i}, " + ", ".join(map(str, row.tolist())) + "\n")
        f.write("*NSET, NSET=FIXED\n")
        fl = sorted(fixed_nodes)
        for i in range(0, len(fl), 10):
            f.write(", ".join(map(str, fl[i:i + 10])) + ",\n")
        if accessory is not None:
            a = accessory
            px = a.get("face_x", -BASE_L / 2)
            cy, cz = a["patch_center_yz"]
            patch = sorted(t for t in used if abs(coords[t][0] - px) < 1e-6
                           and (coords[t][1] - cy) ** 2 + (coords[t][2] - cz) ** 2 <= a["patch_r"] ** 2 + 1e-9)
            if len(patch) < a.get("min_patch_nodes", 20):
                raise RuntimeError(f"accessory patch found only {len(patch)} nodes on the face x={px}")
            # ccx 2.21 has no rotary-inertia element, so the accessory inertia is reproduced with six equal point
            # masses at +/-a (x), +/-b (y), +/-c (z) from the CG: Ixx = m(b2+c2)/3 etc. (all tied rigidly).
            m_t = a["mass_kg"] * 1e-3
            Ixx, Iyy, Izz = a["inertia_tmm2"]
            P_, Q_, R_ = 3 * Ixx / m_t, 3 * Iyy / m_t, 3 * Izz / m_t
            a2, b2, c2 = (Q_ + R_ - P_) / 2, (P_ + R_ - Q_) / 2, (P_ + Q_ - R_) / 2
            if min(a2, b2, c2) < 0:
                raise RuntimeError("accessory inertia not realizable with the six-mass model")
            da, db, dc = math.sqrt(a2), math.sqrt(b2), math.sqrt(c2)
            n_patch_nodes = len(patch)
            n_ref = max(used) + 1
            sats = [(da, 0, 0), (-da, 0, 0), (0, db, 0), (0, -db, 0), (0, 0, dc), (0, 0, -dc)]
            f.write("*NODE\n")
            f.write(f"{n_ref}, {a['cg'][0]}, {a['cg'][1]}, {a['cg'][2]}\n")
            f.write(f"{n_ref + 7}, {a['cg'][0]}, {a['cg'][1]}, {a['cg'][2]}\n")   # rotation node of the rigid body
            sat_ids = []
            for k, (dx, dy, dz) in enumerate(sats, start=1):
                sat_ids.append(n_ref + k)
                f.write(f"{n_ref + k}, {a['cg'][0] + dx:.8g}, {a['cg'][1] + dy:.8g}, {a['cg'][2] + dz:.8g}\n")
            rb = patch + sat_ids
            f.write("*NSET, NSET=RBN\n")
            for i in range(0, len(rb), 10):
                f.write(", ".join(map(str, rb[i:i + 10])) + ",\n")
            f.write("*RIGID BODY, NSET=RBN, REF NODE=%d, ROT NODE=%d\n" % (n_ref, n_ref + 7))
            ne = len(conn)
            f.write("*ELEMENT, TYPE=MASS, ELSET=ACCM\n")
            for k, sid in enumerate(sat_ids, start=1):
                f.write(f"{ne + k}, {sid}\n")
            f.write(f"*MASS, ELSET=ACCM\n{m_t / 6:.8g}\n")
        f.write(f"*MATERIAL, NAME=MAT\n*ELASTIC\n{E}, {nu}\n*DENSITY\n{rho}\n")
        f.write("*SOLID SECTION, ELSET=EALL, MATERIAL=MAT\n*BOUNDARY\nFIXED, 1, 3\n")
        f.write(f"*STEP\n*FREQUENCY\n{n_modes}\n*END STEP\n")

    return dict(n_patch_nodes=(n_patch_nodes if accessory is not None else 0),
                n_nodes=len(used), n_elems=len(conn), n_fixed=len(fixed_nodes), n_fixed_surfaces=len(fixed_surfs),
                volume_mm3=volume_mm3, mass_g=volume_mm3 * rho * 1e6, min_quality=min_quality, min_sj=min_sj,
                min_signed_vol6=float(vol6.min()), order_match_gmsh_raw=gmsh_order_match,
                order_match_written=abaqus_order_match)


# ================================================================ solver
def run_ccx(job, workdir, verbose=True):
    """Run ccx on workdir/job.inp. On failure raise RuntimeError whose message carries the first
    '*ERROR' line from ccx (and, if verbose, print the tail of ccx's output)."""
    workdir = Path(workdir)
    r = subprocess.run(["ccx", job], cwd=workdir, capture_output=True, text=True)
    if r.returncode != 0 or not (workdir / f"{job}.dat").exists():
        first_err = next((ln.strip() for ln in r.stdout.splitlines() if "*ERROR" in ln), "no *ERROR line found")
        n_err = r.stdout.count("*ERROR")
        if verbose:
            print("---- ccx stdout (tail) ----\n" + r.stdout[-1500:])
            print("---- ccx stderr (tail) ----\n" + r.stderr[-800:])
        raise RuntimeError(f"ccx failed for {job} (return code {r.returncode}); {n_err} error line(s), first: {first_err}")
    return r.stdout


def parse_frequencies(dat_path):
    text = Path(dat_path).read_text()
    if "E I G E N V A L U E" not in text:
        raise RuntimeError(f"No eigenvalue table in {dat_path}")
    out = []
    for line in text.split("E I G E N V A L U E")[1].splitlines():
        p = line.split()
        if len(p) == 5 and re.fullmatch(r"\d+", p[0]):
            out.append((int(p[0]), float(p[3])))
    if not out:
        raise RuntimeError(f"Eigenvalue table empty/unparseable in {dat_path}")
    return out


def solve_bracket(rib_t, base_t, rib_h, h, workdir, job=None, n_modes=6, verbose=True, accessory=None):
    """Full pipeline for one design. Returns dict with frequency (mode 1) and mesh/mass info."""
    workdir = Path(workdir)
    workdir.mkdir(parents=True, exist_ok=True)
    job = job or f"br_r{rib_t:g}_b{base_t:g}_h{rib_h:g}_m{h:g}"
    part = make_bracket(rib_t, base_t, rib_h)
    step = workdir / f"{job}.step"
    export_step(part, step)
    info = mesh_step_to_inp(step, workdir / f"{job}.inp", h, hole_boxes(base_t), n_modes=n_modes, accessory=accessory)
    run_ccx(job, workdir, verbose=verbose)
    freqs = parse_frequencies(workdir / f"{job}.dat")
    info.update(f1_hz=freqs[0][1], freqs=[f for _, f in freqs], cad_volume_mm3=float(part.volume))
    info["cad_mass_g"] = info["cad_volume_mm3"] * RHO * 1e6
    return info
