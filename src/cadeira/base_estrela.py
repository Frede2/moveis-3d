"""Base em estrela de 5 braços em alumínio polido + pistão + rodízios 60 mm, em metros, eixo em (0,0)."""
import numpy as np
import trimesh
from trimesh.visual.material import PBRMaterial

ALU = PBRMaterial(name="aluminio_polido", baseColorFactor=[0.91, 0.92, 0.93, 1], metallicFactor=1.0, roughnessFactor=0.07)
CHROME = PBRMaterial(name="cromado", baseColorFactor=[0.95, 0.95, 0.96, 1], metallicFactor=1.0, roughnessFactor=0.05)
RUBBER = PBRMaterial(name="borracha_preta", baseColorFactor=[0.025, 0.025, 0.025, 1], metallicFactor=0.0, roughnessFactor=0.5)
BLACK = PBRMaterial(name="plastico_preto", baseColorFactor=[0.03, 0.03, 0.03, 1], metallicFactor=0.0, roughnessFactor=0.35)


def lathe(profile, sections=96):
    m = trimesh.creation.revolve(np.array(profile, float), sections=sections)
    m.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    m.merge_vertices(); m.fix_normals(); return m


def section(r, a, width, y_bot, y_top, n=40):
    """perfil em U invertido arredondado (superelipse) no plano perpendicular ao braço."""
    d = np.array([np.cos(a), 0, np.sin(a)]); s = np.array([-np.sin(a), 0, np.cos(a)])
    t = np.linspace(0, np.pi, n)
    u = np.sign(np.cos(t)) * np.abs(np.cos(t)) ** 0.45 * width / 2
    w = np.abs(np.sin(t)) ** 0.45 * (y_top - y_bot) + y_bot
    top = d * r + np.outer(u, s) + np.outer(w, [0, 1, 0])
    bot = d * r + np.outer([width / 2 * 0.92, -width / 2 * 0.92], s) + np.outer([y_bot, y_bot], [0, 1, 0])
    return np.vstack([top, bot])


def build_base(top=0.30, R_TIP=0.335, R_CAST=0.35, n_arms=5, start_deg=90.0):
    parts = []
    hub = lathe([(0, 0.088), (0.046, 0.088), (0.052, 0.096), (0.052, 0.140), (0.044, 0.152), (0, 0.152)])
    parts.append(("base_cubo", hub, ALU))
    for i in range(n_arms):
        a = np.radians(start_deg + 360 / n_arms * i)
        pts = np.vstack([section(0.03, a, 0.060, 0.094, 0.150),
                         section(0.20, a, 0.046, 0.086, 0.126),
                         section(R_TIP, a, 0.036, 0.080, 0.104),
                         section(R_TIP + 0.012, a, 0.030, 0.082, 0.100)])
        # dois cascos convexos (troço interior + exterior) para o braço descer em curva suave
        h1 = trimesh.convex.convex_hull(pts[:2 * 42]); h2 = trimesh.convex.convex_hull(pts[42:])
        arm = trimesh.util.concatenate([h1, h2]); parts.append((f"base_braco{i}", arm, ALU))
        # rodízio: haste, corpo, duas rodas
        c = np.array([np.cos(a) * R_CAST, 0, np.sin(a) * R_CAST])
        yaw = a + np.radians(15 * ((i * 37) % 5 - 2))   # orientações ligeiramente diferentes
        T = trimesh.transformations.rotation_matrix(-yaw, [0, 1, 0])
        stem = trimesh.creation.cylinder(radius=0.007, height=0.03, sections=24); stem.apply_translation([0, 0.078, 0])
        body = trimesh.creation.box([0.05, 0.03, 0.022]); body.apply_translation([0.008, 0.052, 0])
        wheels = []
        for side in (-1, 1):
            w = trimesh.creation.cylinder(radius=0.03, height=0.016, sections=40)
            w.apply_translation([0, 0, side * 0.019]); w.apply_translation([0.014, 0.030, 0]); wheels.append(w)
        hubcap = trimesh.creation.cylinder(radius=0.011, height=0.056, sections=24); hubcap.apply_translation([0.014, 0.030, 0])
        for nm, g, mt in (("haste", stem, CHROME), ("corpo", body, BLACK), ("rodas", trimesh.util.concatenate(wheels), RUBBER), ("eixo", hubcap, CHROME)):
            g.apply_transform(T); g.apply_translation(c); parts.append((f"rodizio{i}_{nm}", g, mt))
    sleeve = lathe([(0, 0.15), (0.030, 0.15), (0.030, 0.215), (0, 0.215)], 64)
    ring = lathe([(0, 0.215), (0.031, 0.215), (0.031, 0.222), (0, 0.222)], 64)
    piston = lathe([(0, 0.222), (0.0245, 0.222), (0.0245, top), (0, top)], 64)
    parts += [("pistao_manga", sleeve, CHROME), ("pistao_anel", ring, BLACK), ("pistao", piston, CHROME)]
    return parts
