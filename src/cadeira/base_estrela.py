"""Base em estrela de 5 braços em alumínio polido + pistão + rodízios duplos com capa (60 mm), em metros.
Tudo construído com secções suaves (loft) e normais com vincos só onde há arestas reais."""
import numpy as np
import trimesh
from trimesh.visual.material import PBRMaterial
import os
Q = 0.5 if os.environ.get("LOW") == "1" else 1.0   # versão iPhone: menos segmentos
S = lambda n: max(12, int(n * Q))

ALU = PBRMaterial(name="aluminio_polido", baseColorFactor=[0.91, 0.92, 0.93, 1], metallicFactor=1.0, roughnessFactor=0.09)
CHROME = PBRMaterial(name="cromado", baseColorFactor=[0.95, 0.95, 0.96, 1], metallicFactor=1.0, roughnessFactor=0.05)
RUBBER = PBRMaterial(name="borracha_preta", baseColorFactor=[0.03, 0.03, 0.032, 1], metallicFactor=0.0, roughnessFactor=0.55)
BLACK = PBRMaterial(name="plastico_preto", baseColorFactor=[0.035, 0.035, 0.037, 1], metallicFactor=0.0, roughnessFactor=0.32)
GREY = PBRMaterial(name="plastico_cinza", baseColorFactor=[0.32, 0.33, 0.34, 1], metallicFactor=0.3, roughnessFactor=0.35)


def shade(m, angle_deg=35):
    """normais suaves com vincos acima de angle_deg."""
    m.merge_vertices()
    return trimesh.graph.smooth_shade(m, angle=np.radians(angle_deg))


def lathe(profile, sections=128, angle=35):
    m = trimesh.creation.revolve(np.array(profile, float), sections=S(sections))
    m.apply_transform(trimesh.transformations.rotation_matrix(-np.pi / 2, [1, 0, 0]))
    m.fix_normals()
    return shade(m, angle)


def fillet_profile(pts, r=0.004, n=6):
    """arredonda os cantos de um perfil (lista r,y) com arcos simples."""
    pts = np.array(pts, float); out = [pts[0]]
    for i in range(1, len(pts) - 1):
        a, b, c = pts[i - 1], pts[i], pts[i + 1]
        u = (a - b) / (np.linalg.norm(a - b) + 1e-9); w = (c - b) / (np.linalg.norm(c - b) + 1e-9)
        rr = min(r, np.linalg.norm(a - b) / 2, np.linalg.norm(c - b) / 2)
        p0, p1 = b + u * rr, b + w * rr
        for t in np.linspace(0, 1, n):
            out.append((1 - t) ** 2 * p0 + 2 * (1 - t) * t * b + t ** 2 * p1)
    out.append(pts[-1]); return np.array(out)


def ring(width, height, n=None, ex=0.38, flat=0.55):
    """secção do braço: cúpula em cima (superelipse), base quase plana com cantos boleados."""
    n = n or S(48)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    c, s = np.cos(t), np.sin(t)
    u = np.sign(c) * np.abs(c) ** ex * width / 2
    w = np.where(s >= 0, np.abs(s) ** 0.6 * height, -np.abs(s) ** ex * height * 0.12)
    return np.stack([u, w], 1)


def loft(rings3d, cap=True):
    """une anéis (k, n, 3) num tubo com quads -> triângulos; tampa as pontas."""
    R = np.asarray(rings3d); k, n, _ = R.shape
    V = R.reshape(-1, 3); F = []
    for i in range(k - 1):
        for j in range(n):
            a, b = i * n + j, i * n + (j + 1) % n; c, d = a + n, b + n
            F += [[a, c, b], [b, c, d]]
    if cap:
        V = np.vstack([V, R[0].mean(0), R[-1].mean(0)]); c0, c1 = len(V) - 2, len(V) - 1
        for j in range(n):
            F.append([c0, (j + 1) % n, j]); F.append([c1, (k - 1) * n + j, (k - 1) * n + (j + 1) % n])
    m = trimesh.Trimesh(V, np.array(F), process=True); m.fix_normals(); return m


def arm(a, r0=0.035, r1=0.338, k=None):
    k = k or S(60)
    d = np.array([np.cos(a), 0, np.sin(a)]); s = np.array([-np.sin(a), 0, np.cos(a)])
    rings = []
    ts = np.linspace(0, 1, k)
    for t in ts:
        r = r0 + (r1 - r0) * t
        width = 0.064 - 0.028 * t ** 0.8
        height = 0.050 - 0.024 * t ** 0.9
        ybot = 0.100 - 0.020 * (np.sin(t * np.pi / 2))              # desce em curva suave
        # ponta arredondada: os últimos 8% fecham em semicírculo
        if t > 0.92:
            q = (t - 0.92) / 0.08; f = np.sqrt(max(1 - q ** 2, 0.02)); width *= f; height = height * (0.55 + 0.45 * f)
        pr = ring(width, height)
        pts = d * r + np.outer(pr[:, 0], s) + np.outer(pr[:, 1] + ybot, [0, 1, 0])
        rings.append(pts)
    return shade(loft(np.array(rings)), 50)


def superellipsoid(a, b, c, e1=0.25, e2=0.25, nu=None, nv=None):
    nu, nv = nu or S(40), nv or S(24)
    u = np.linspace(-np.pi, np.pi, nu, endpoint=False); v = np.linspace(-np.pi / 2, np.pi / 2, nv)
    U, Vv = np.meshgrid(u, v)
    f = lambda w, e: np.sign(w) * np.abs(w) ** e
    X = a * f(np.cos(Vv), e1) * f(np.cos(U), e2); Y = b * f(np.sin(Vv), e1); Z = c * f(np.cos(Vv), e1) * f(np.sin(U), e2)
    rings = np.stack([X, Y, Z], -1)
    return shade(loft(rings[1:-1]), 60)


def wheel():
    tire = fillet_profile([(0.012, -0.009), (0.030, -0.009), (0.030, 0.009), (0.012, 0.009)], 0.006, 8)
    t = lathe([(0.012, -0.009)] + [tuple(p) for p in tire[1:-1]] + [(0.012, 0.009)], 64, 40)
    t.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))   # eixo em Z
    cap = lathe([(0, -0.0085), (0.0125, -0.0085), (0.0125, 0.0085), (0, 0.0085)], 48)
    cap.apply_transform(trimesh.transformations.rotation_matrix(np.pi / 2, [1, 0, 0]))
    return t, cap


def caster():
    """rodízio duplo: duas rodas, corpo central com capa arredondada, haste."""
    parts = []
    for side in (-1, 1):
        t, cap = wheel(); off = [0.012, 0.030, side * 0.0195]
        t.apply_translation(off); cap.apply_translation(off)
        parts += [(t, RUBBER), (cap, GREY)]
    hood = superellipsoid(0.034, 0.024, 0.0105, 0.35, 0.3); hood.apply_translation([0.010, 0.044, 0])
    neck = lathe(fillet_profile([(0, 0.060), (0.013, 0.060), (0.013, 0.074), (0, 0.074)], 0.003), 48)
    stem = lathe([(0, 0.07), (0.0055, 0.07), (0.0055, 0.086), (0, 0.086)], 32)
    parts += [(hood, BLACK), (neck, BLACK), (stem, CHROME)]
    return parts


def build_base(top=0.30, R_TIP=0.338, R_CAST=0.338, n_arms=5, start_deg=90.0):
    parts = []
    hub = lathe(fillet_profile([(0, 0.084), (0.050, 0.084), (0.058, 0.100), (0.058, 0.138), (0.046, 0.156), (0, 0.156)], 0.006))
    parts.append(("base_cubo", hub, ALU))
    for i in range(n_arms):
        a = np.radians(start_deg + 360 / n_arms * i)
        parts.append((f"base_braco{i}", arm(a, r1=R_TIP + 0.012), ALU))
        # casquilho na ponta do braço (onde entra a haste do rodízio)
        boss = lathe(fillet_profile([(0, 0.080), (0.011, 0.080), (0.011, 0.098), (0, 0.098)], 0.003), 40)
        boss.apply_translation([np.cos(a) * R_CAST, 0, np.sin(a) * R_CAST]); parts.append((f"base_casquilho{i}", boss, ALU))
        yaw = a + np.radians(20 * ((i * 37) % 5 - 2))
        T = trimesh.transformations.rotation_matrix(-yaw, [0, 1, 0])
        for j, (g, mt) in enumerate(caster()):
            g.apply_transform(T); g.apply_translation([np.cos(a) * R_CAST, 0, np.sin(a) * R_CAST])
            parts.append((f"rodizio{i}_{j}", g, mt))
    sleeve = lathe(fillet_profile([(0, 0.150), (0.031, 0.150), (0.031, 0.228), (0.0255, 0.234), (0, 0.234)], 0.003))
    ring_ = lathe(fillet_profile([(0, 0.228), (0.033, 0.228), (0.033, 0.238), (0, 0.238)], 0.002))
    piston = lathe([(0, 0.236), (0.0245, 0.236), (0.0245, top), (0, top)], 96)
    parts += [("pistao_manga", sleeve, CHROME), ("pistao_anel", ring_, BLACK), ("pistao", piston, CHROME)]
    return parts
