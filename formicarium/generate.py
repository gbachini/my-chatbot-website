#!/usr/bin/env python3
"""
Modular 3D-printable ant farm (formicarium) generator.

Produces a family of snap/friction-fit modules — nest chambers, connecting
tubes, an outworld foraging box, a water tower and caps — that all share ONE
port standard, so any module connects to any tube on any side.

Run:  python generate.py
Out:  ./stl/*.stl  and  ./formicarium_preview.png

Everything is parametric: edit the `P` dataclass to rescale the whole system
for a different ant species (e.g. bump `tube_id` for larger Camponotus).
"""

from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import trimesh
from trimesh.creation import annulus, box, cylinder
from trimesh.transformations import rotation_matrix, translation_matrix

HERE = os.path.dirname(os.path.abspath(__file__))
STL_DIR = os.path.join(HERE, "stl")
EPS = 0.01  # tiny overshoot so cut faces are clean, not coincident
SEG = 64    # cylinder facets (smooth bores)


# --------------------------------------------------------------------------- #
# Global parameters — the whole system scales from here.
# --------------------------------------------------------------------------- #
@dataclass
class Params:
    wall: float = 3.0            # everything's wall thickness (mm)
    chamber_h: float = 16.0      # internal head-height of a nest chamber
    ledge: float = 3.0           # rim ledge the lid rests on
    lid_th: float = 3.0          # lid plate thickness (also recess depth)

    tube_id: float = 8.0         # ant passage bore (inner diameter)
    tube_od: float = 12.0        # tube / port outer diameter
    plug_clearance: float = 0.25  # friction-fit slack on inserts
    port_len: float = 8.0        # how far a port bore reaches through a wall

    footprint: float = 60.0      # square nest-module grid size
    corner_r: float = 8.0        # rounded chamber corner radius
    outworld: float = 100.0      # foraging box footprint
    outworld_h: float = 30.0     # foraging box wall height
    tower_h: float = 45.0        # water tower height

    @property
    def module_h(self) -> float:
        # floor + chamber + lid recess
        return self.wall + self.chamber_h + self.lid_th

    @property
    def port_z(self) -> float:
        # port axis sits at the vertical centre of the chamber
        return self.wall + self.chamber_h / 2.0

    @property
    def socket_d(self) -> float:
        # module-side hole a tube end press-fits into
        return self.tube_od + self.plug_clearance


P = Params()


# --------------------------------------------------------------------------- #
# Small geometry helpers
# --------------------------------------------------------------------------- #
def cyl(radius, height, transform=None):
    return cylinder(radius=radius, height=height, sections=SEG, transform=transform)


def rounded_box(w, l, h, r):
    """A rounded-rectangle prism, base centred on origin (spans z 0..h)."""
    r = min(r, w / 2 - EPS, l / 2 - EPS)
    parts = [
        box(extents=(w - 2 * r, l, h)),
        box(extents=(w, l - 2 * r, h)),
    ]
    for sx in (-1, 1):
        for sy in (-1, 1):
            c = cyl(r, h, translation_matrix([sx * (w / 2 - r), sy * (l / 2 - r), 0]))
            parts.append(c)
    m = trimesh.boolean.union(parts, engine="manifold")
    m.apply_translation([0, 0, h / 2])
    return m


def axis_cylinder(radius, length, center, axis):
    """A cylinder of `length` along 'x'|'y'|'z', centred at world `center`."""
    T = np.eye(4)
    if axis == "x":
        T = rotation_matrix(np.pi / 2, [0, 1, 0])
    elif axis == "y":
        T = rotation_matrix(np.pi / 2, [1, 0, 0])
    c = cyl(radius, length, T)
    c.apply_translation(center)
    return c


def port_bore(face, p: Params):
    """Cutter for a port passage through a perimeter wall of a nest module.

    `face` is one of 'x+','x-','y+','y-'. Bore reaches from just outside the
    wall into the chamber cavity, at the shared port height.
    """
    half = p.footprint / 2.0
    r = p.socket_d / 2.0
    length = p.wall + p.port_len
    # centre the bore so it protrudes ~2mm outside and reaches into the cavity
    reach = half - length / 2.0 + 2.0
    if face == "x+":
        return axis_cylinder(r, length, [reach, 0, p.port_z], "x")
    if face == "x-":
        return axis_cylinder(r, length, [-reach, 0, p.port_z], "x")
    if face == "y+":
        return axis_cylinder(r, length, [0, reach, p.port_z], "y")
    if face == "y-":
        return axis_cylinder(r, length, [0, -reach, p.port_z], "y")
    raise ValueError(face)


# --------------------------------------------------------------------------- #
# Modules
# --------------------------------------------------------------------------- #
def nest_module(p: Params = P):
    """A 60x60 nest block: three chambers linked by ant channels, a port on
    every side, and a rebate that a drop-in lid seats into."""
    f, w = p.footprint, p.wall
    H = p.module_h
    body = box(extents=(f, f, H))
    body.apply_translation([0, 0, H / 2])

    cutters = []

    # main chamber cavity — inset by (wall + ledge) so a lid ledge remains
    inset = w + p.ledge
    cav_w = f - 2 * inset
    cav_top = p.wall + p.chamber_h            # z where chamber ceiling / ledge is
    cav = rounded_box(cav_w, cav_w, p.chamber_h + EPS, p.corner_r)
    cav.apply_translation([0, 0, p.wall + (p.chamber_h + EPS) / 2])
    cutters.append(cav)

    # lid recess: shallow, wider than the cavity, leaving the ledge ring
    rec_w = f - 2 * w
    rec = box(extents=(rec_w, rec_w, p.lid_th + EPS))
    rec.apply_translation([0, 0, H - p.lid_th / 2 + EPS / 2])
    cutters.append(rec)

    # four ports
    for face in ("x+", "x-", "y+", "y-"):
        cutters.append(port_bore(face, p))

    mesh = trimesh.boolean.difference([body] + cutters, engine="manifold")

    # two internal dividers (with offset gaps) -> a 3-chamber labyrinth
    div_t = w
    div_h = p.chamber_h
    gap = p.tube_id + 2.0
    dividers = []
    for i, sx in enumerate((-1, 1)):
        x = sx * cav_w / 6.0
        # a divider that spans most of the cavity but leaves a channel gap,
        # alternating side so ants must wind through all three chambers
        length = cav_w - gap
        d = box(extents=(div_t, length, div_h))
        yoff = (gap / 2.0) * (1 if i == 0 else -1)
        d.apply_translation([x, yoff, p.wall + div_h / 2])
        dividers.append(d)
    mesh = trimesh.boolean.union([mesh] + dividers, engine="manifold")
    return mesh


def nest_lid(p: Params = P):
    """Flat lid that drops into the nest recess, with ventilation holes too
    small for ants to pass."""
    f, w = p.footprint, p.wall
    rec_w = f - 2 * w - p.plug_clearance
    plate = box(extents=(rec_w, rec_w, p.lid_th))
    plate.apply_translation([0, 0, p.lid_th / 2])

    holes = []
    vent_r = 1.0  # 2mm holes: airflow, no escape
    n = 4
    step = rec_w / (n + 1)
    start = -rec_w / 2 + step
    for i in range(n):
        for j in range(n):
            x = start + i * step
            y = start + j * step
            holes.append(axis_cylinder(vent_r, p.lid_th + 2 * EPS, [x, y, p.lid_th / 2], "z"))
    return trimesh.boolean.difference([plate] + holes, engine="manifold")


def tube(length, p: Params = P):
    """A straight connector tube: bore = ant passage, OD press-fits any port.
    Lies along Z, base on the bed."""
    t = annulus(r_min=p.tube_id / 2, r_max=p.tube_od / 2, height=length, sections=SEG)
    t.apply_translation([0, 0, length / 2])
    return t


def tube_elbow(p: Params = P):
    """A 90-degree elbow that turns a run of tubing around a corner."""
    arm = 22.0
    ro, ri = p.tube_od / 2, p.tube_id / 2
    # solid L
    solid = trimesh.boolean.union(
        [
            cyl(ro, arm, translation_matrix([0, 0, arm / 2])),               # up Z
            axis_cylinder(ro, arm, [arm / 2, 0, 0], "x"),                    # out X
        ],
        engine="manifold",
    )
    # hollow bore L (arms overshoot to guarantee the corner passage connects)
    bore = trimesh.boolean.union(
        [
            cyl(ri, arm + ro, translation_matrix([0, 0, (arm + ro) / 2 - ro])),
            axis_cylinder(ri, arm + ro, [(arm + ro) / 2 - ro, 0, 0], "x"),
        ],
        engine="manifold",
    )
    return trimesh.boolean.difference([solid, bore], engine="manifold")


def coupler(p: Params = P):
    """Short double-ended tube to butt two module ports directly together."""
    return tube(2 * p.port_len + 4.0, p)


def port_plug(p: Params = P):
    """A cap that seals an unused port (solid, with a grab flange)."""
    plug_r = p.socket_d / 2 - p.plug_clearance / 2
    body = cyl(plug_r, p.port_len, translation_matrix([0, 0, p.port_len / 2]))
    flange = cyl(plug_r + 2.0, 2.5, translation_matrix([0, 0, p.port_len + 1.25]))
    return trimesh.boolean.union([body, flange], engine="manifold")


def outworld(p: Params = P):
    """A larger open foraging / feeding box with an anti-escape overhang lip
    and one port to connect the nest."""
    f, w, h = p.outworld, p.wall, p.outworld_h
    body = box(extents=(f, f, h))
    body.apply_translation([0, 0, h / 2])

    cavity = box(extents=(f - 2 * w, f - 2 * w, h))  # open top
    cavity.apply_translation([0, 0, w + h / 2])
    mesh = trimesh.boolean.difference([body, cavity], engine="manifold")

    # inward overhang lip at the top rim (ants can't climb over it)
    lip_out = f - 2 * w
    lip_in = f - 2 * w - 2 * 6.0
    outer = box(extents=(lip_out, lip_out, w))
    inner = box(extents=(lip_in, lip_in, w + 2 * EPS))
    lip = trimesh.boolean.difference([outer, inner], engine="manifold")
    lip.apply_translation([0, 0, h - w / 2])
    mesh = trimesh.boolean.union([mesh, lip], engine="manifold")

    # one port, low on a wall
    r = p.socket_d / 2
    length = w + p.port_len
    reach = f / 2 - length / 2 + 2.0
    portz = w + p.tube_od / 2 + 1.0
    mesh = trimesh.boolean.difference(
        [mesh, axis_cylinder(r, length, [reach, 0, portz], "x")], engine="manifold"
    )
    return mesh


def water_tower(p: Params = P):
    """A tower holding a water reservoir; ants sip through a low cotton port."""
    f, w, h = p.footprint, p.wall, p.tower_h
    body = box(extents=(f, f, h))
    body.apply_translation([0, 0, h / 2])

    well_r = f / 2 - w - 4.0
    well = cyl(well_r, h, translation_matrix([0, 0, w + h / 2]))  # open top
    mesh = trimesh.boolean.difference([body, well], engine="manifold")

    # low wicking port (holds cotton; ants drink at the tube)
    r = p.socket_d / 2
    length = w + p.port_len + well_r
    reach = f / 2 - length / 2 + 2.0
    portz = w + p.tube_od / 2 + 1.0
    mesh = trimesh.boolean.difference(
        [mesh, axis_cylinder(r, length, [reach, 0, portz], "x")], engine="manifold"
    )
    return mesh


# --------------------------------------------------------------------------- #
# Build / validate / preview
# --------------------------------------------------------------------------- #
def build_all():
    return {
        "nest_module": nest_module(),
        "nest_lid": nest_lid(),
        "tube_short_25mm": tube(25),
        "tube_long_45mm": tube(45),
        "tube_elbow": tube_elbow(),
        "coupler": coupler(),
        "port_plug": port_plug(),
        "outworld": outworld(),
        "water_tower": water_tower(),
    }


def validate_and_export(meshes):
    os.makedirs(STL_DIR, exist_ok=True)
    print(f"{'module':<18}{'tris':>8}{'watertight':>12}{'winding':>9}"
          f"{'vol(cm3)':>10}   bbox(mm)")
    print("-" * 78)
    ok = True
    for name, m in meshes.items():
        m.process(validate=True)
        m.merge_vertices()
        wt = m.is_watertight
        wc = m.is_winding_consistent
        vol = m.volume / 1000.0
        bb = m.bounding_box.extents
        if not wt or vol <= 0:
            ok = False
        flag = "" if (wt and vol > 0) else "  <-- CHECK"
        print(f"{name:<18}{len(m.faces):>8}{str(wt):>12}{str(wc):>9}"
              f"{vol:>10.1f}   {bb[0]:.0f}x{bb[1]:.0f}x{bb[2]:.0f}{flag}")
        m.export(os.path.join(STL_DIR, f"{name}.stl"))
    print("-" * 78)
    print("ALL PRINTABLE" if ok else "SOME MESHES NOT WATERTIGHT")
    return ok


NEST = "#2e7d32"
TUBE = "#26A69A"
OUT = "#FFA726"
WATER = "#42a5f5"
LID = "#a5d6a7"
PLUG = "#8d6e63"


def _draw(ax, mesh, color, shade=True):
    """Add a mesh to a 3D axis with simple face shading for depth."""
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection

    tris = mesh.vertices[mesh.faces]
    pc = Poly3DCollection(tris, alpha=1.0)
    if shade:
        # lambert-ish shading from a fixed light so form reads clearly
        n = mesh.face_normals
        light = np.array([0.3, -0.4, 0.85])
        light = light / np.linalg.norm(light)
        base = np.array(matplotlib_to_rgb(color))
        lit = 0.45 + 0.55 * np.clip(n @ light, 0, 1)[:, None]
        pc.set_facecolor(np.clip(base[None, :] * lit, 0, 1))
    else:
        pc.set_facecolor(color)
    pc.set_edgecolor((0, 0, 0, 0.05))
    pc.set_linewidth(0.2)
    ax.add_collection3d(pc)


def matplotlib_to_rgb(c):
    import matplotlib.colors as mc
    return mc.to_rgb(c)


def _frame(ax, pts, elev=30, azim=-58):
    mins, maxs = pts.min(0), pts.max(0)
    center = (mins + maxs) / 2
    span = (maxs - mins).max() / 2 * 1.05
    ax.set_xlim(center[0] - span, center[0] + span)
    ax.set_ylim(center[1] - span, center[1] + span)
    ax.set_zlim(center[2] - span, center[2] + span)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()


def render_preview(meshes):
    """Two renders: an exploded assembled layout, and a parts catalog."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    f = P.footprint
    scene = []  # (mesh, color)

    def place(m, xyz, color, rot=None):
        c = m.copy()
        if rot is not None:
            c.apply_transform(rot)
        c.apply_translation(xyz)
        scene.append((c, color))

    ROT_X = rotation_matrix(np.pi / 2, [0, 1, 0])   # tube Z-axis -> X
    ROT_Y = rotation_matrix(np.pi / 2, [1, 0, 0])   # tube Z-axis -> Y

    # --- central nest, lid floated above (exploded so chambers show) ---
    place(meshes["nest_module"], [0, 0, 0], NEST)
    place(meshes["nest_lid"], [0, 0, P.module_h + 20], LID)

    # --- east: long tube -> outworld ---
    place(meshes["tube_long_45mm"], [f / 2 + 4, 0, P.port_z], TUBE, ROT_X)
    place(meshes["outworld"], [f / 2 + 60 + P.outworld / 2, 0, 0], OUT)

    # --- north: coupler -> second nest (+ floated lid) ---
    place(meshes["coupler"], [0, f / 2 + 4, P.port_z], TUBE, ROT_Y)
    place(meshes["nest_module"], [0, f + 28, 0], NEST)
    place(meshes["nest_lid"], [0, f + 28, P.module_h + 20], LID)

    # --- west: short tube -> water tower ---
    place(meshes["tube_short_25mm"], [-f / 2 - 29, 0, P.port_z], TUBE, ROT_X)
    place(meshes["water_tower"], [-f - 40 - f / 2, 0, 0], WATER)

    fig = plt.figure(figsize=(12, 9))
    ax = fig.add_subplot(111, projection="3d")
    allpts = []
    for m, color in scene:
        _draw(ax, m, color)
        allpts.append(m.vertices)
    _frame(ax, np.vstack(allpts), elev=34, azim=-56)
    ax.set_title("Modular Formicarium — exploded assembly\n"
                 "nest · tubes · outworld · water tower (lids floated to show chambers)",
                 fontsize=13, color=NEST)
    fig.tight_layout()
    out1 = os.path.join(HERE, "formicarium_preview.png")
    fig.savefig(out1, dpi=130, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"preview -> {out1}")

    # --- parts catalog ---
    catalog = [
        ("nest_module", NEST), ("nest_lid", LID), ("outworld", OUT),
        ("water_tower", WATER), ("tube_long_45mm", TUBE), ("tube_short_25mm", TUBE),
        ("tube_elbow", TUBE), ("coupler", TUBE), ("port_plug", PLUG),
    ]
    fig = plt.figure(figsize=(12, 12))
    for i, (name, color) in enumerate(catalog):
        ax = fig.add_subplot(3, 3, i + 1, projection="3d")
        m = meshes[name]
        _draw(ax, m, color)
        _frame(ax, m.vertices, elev=28, azim=-58)
        bb = m.bounding_box.extents
        ax.set_title(f"{name}\n{bb[0]:.0f}x{bb[1]:.0f}x{bb[2]:.0f} mm",
                     fontsize=11, color="#333")
    fig.suptitle("Formicarium parts catalog — every module shares one port standard",
                 fontsize=15, color=NEST, y=0.995)
    fig.tight_layout()
    out2 = os.path.join(HERE, "formicarium_parts.png")
    fig.savefig(out2, dpi=120, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"catalog -> {out2}")
    return out1, out2


def main():
    print("Building modular formicarium...\n")
    meshes = build_all()
    ok = validate_and_export(meshes)
    render_preview(meshes)
    if not ok:
        raise SystemExit("Some meshes were not watertight — see table above.")
    print("\nDone. STLs in ./stl/")


if __name__ == "__main__":
    main()
