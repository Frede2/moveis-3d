"""Detalhes que distinguem a cadeira: suporte traseiro em alumínio polido com painel escuro,
e a costura dupla (pesponto) na costura horizontal das costas. Coordenadas finais em metros."""
import numpy as np
import trimesh
from trimesh.visual.material import PBRMaterial
from base_estrela import shade, loft

ALU = PBRMaterial(name="aluminio_suporte", baseColorFactor=[0.92, 0.92, 0.93, 1], metallicFactor=1.0, roughnessFactor=0.06)
PANEL = PBRMaterial(name="painel_escuro", baseColorFactor=[0.012, 0.013, 0.018, 1], metallicFactor=0.0, roughnessFactor=0.3)
THREAD = PBRMaterial(name="linha_costura", baseColorFactor=[0.030, 0.030, 0.032, 1], metallicFactor=0.0, roughnessFactor=0.65)
GROOVE = PBRMaterial(name="vinco_costura", baseColorFactor=[0.018, 0.018, 0.02, 1], metallicFactor=0.0, roughnessFactor=0.55)


def trapezoid(wb, wt, h, r=0.012, inset=0.0, n_arc=8):
    """contorno (u, v) de um trapézio de cantos boleados, base em v=0; 'inset' encolhe para dentro."""
    P = np.array([[-wb / 2, 0], [wb / 2, 0], [wt / 2, h], [-wt / 2, h]], float)
    # encolher: desloca cada aresta para dentro e intersecta
    if inset:
        L = []
        for i in range(4):
            a, b = P[i], P[(i + 1) % 4]; d = (b - a) / np.linalg.norm(b - a); nrm = np.array([-d[1], d[0]])
            L.append((a + nrm * inset, d))
        Q = []
        for i in range(4):
            (p1, d1), (p2, d2) = L[i - 1], L[i]
            t = np.linalg.solve(np.array([d1, -d2]).T, p2 - p1)[0]; Q.append(p1 + d1 * t)
        P = np.array(Q)
    out = []
    for i in range(4):
        a, b, c = P[i - 1], P[i], P[(i + 1) % 4]
        u = (a - b) / np.linalg.norm(a - b); w = (c - b) / np.linalg.norm(c - b)
        p0, p1 = b + u * r, b + w * r
        for t in np.linspace(0, 1, n_arc):
            out.append((1 - t) ** 2 * p0 + 2 * (1 - t) * t * b + t ** 2 * p1)
    return np.array(out)


def resample(c, n):
    seg = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([c, c[:1]]), axis=0), axis=1))]
    t = np.linspace(0, seg[-1], n, endpoint=False)
    cc = np.vstack([c, c[:1]])
    return np.stack([np.interp(t, seg, cc[:, k]) for k in range(2)], 1)


SUP = dict(bottom=(0.0, 0.398, -0.279), top=(0.545, -0.239), wb=0.34, wt=0.24)


def sup_frame(bottom=None, top=None):
    o = np.array(bottom or SUP["bottom"], float); ty, tz = top or SUP["top"]
    up = np.array([0, ty - o[1], tz - o[2]]); h = np.linalg.norm(up); up /= h
    ex = np.array([1.0, 0, 0]); nrm = np.cross(ex, up)
    if nrm[2] > 0: nrm = -nrm
    return o, ex, up, nrm, h


def inside_bracket(P, margin=0.004, depth=0.06):
    """pontos dentro do volume do suporte (para apagar a placa da IA e a pele que ele ocupa)."""
    o, ex, up, nrm, h = sup_frame(); wb, wt = SUP["wb"], SUP["wt"]
    q = P - o; u, v, w = q @ ex, q @ up, q @ nrm
    half = (wb + (wt - wb) * np.clip(v / h, 0, 1)) / 2
    return (v > margin) & (v < h - margin) & (np.abs(u) < half - margin) & (w > -depth) & (w < 0.07)


def suporte():
    """suporte traseiro encastrado: aro polido chanfrado + painel escuro; em cima entra na pele,
    em baixo continua numa ligação polida até ao mecanismo debaixo do assento."""
    o, ex, up, nrm, h = sup_frame(); wb, wt = SUP["wb"], SUP["wt"]
    N = 96
    def ring(inset, depth, r):
        c = resample(trapezoid(wb, wt, h, r=r, inset=inset), N)
        return o + np.outer(c[:, 0], ex) + np.outer(c[:, 1], up) + nrm * depth
    rings = [ring(0.004, -0.065, 0.012), ring(0.0, -0.004, 0.014), ring(0.0015, 0.0, 0.0125),
             ring(0.016, -0.002, 0.008), ring(0.0185, -0.0045, 0.006)]
    V, F = _tube(np.array(rings))
    a0 = rings[0]; V = np.vstack([V, a0.mean(0)]); c = len(V) - 1
    F = np.vstack([F, [[c, (j + 1) % N, j] for j in range(N)]])          # tampa de trás
    frame = trimesh.Trimesh(V, F, process=True); frame.fix_normals(); frame = shade(frame, 30)
    pc = resample(trapezoid(wb, wt, h, r=0.006, inset=0.0185), N)
    pts = o + np.outer(pc[:, 0], ex) + np.outer(pc[:, 1], up) + nrm * -0.0045
    Vp = np.vstack([pts, pts.mean(0)]); Fp = [[N, i, (i + 1) % N] for i in range(N)]
    panel = trimesh.Trimesh(Vp, np.array(Fp), process=True)
    back = panel.copy(); back.invert(); panel = trimesh.util.concatenate([panel, back])
    # ligação: do fundo do suporte para a frente, por baixo do encosto, até ao braço do mecanismo
    k = 28; rr = []
    for t in np.linspace(0, 1, k):
        z = (o[2] + 0.012) * (1 - t) + (-0.085) * t
        y = (o[1] + 0.006) * (1 - t) + 0.372 * t - 0.012 * np.sin(np.pi * t)
        wdt = 0.20 * (1 - t) ** 1.4 + 0.085 * (1 - (1 - t) ** 1.4)
        hgt = 0.030 * (1 - t) + 0.026 * t
        pr = ring2(wdt, hgt)
        rr.append(np.stack([pr[:, 0], y + pr[:, 1], np.full(len(pr), z)], 1))
    link = shade(loft(np.array(rr)), 45)
    return [("suporte_aro", frame, ALU), ("suporte_painel", panel, PANEL), ("suporte_ligacao", link, ALU)]


def ring2(width, height, n=40, ex_=0.3):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([np.sign(np.cos(t)) * np.abs(np.cos(t)) ** ex_ * width / 2,
                     np.sign(np.sin(t)) * np.abs(np.sin(t)) ** ex_ * height / 2], 1)


def _tube(R):
    k, n, _ = R.shape; V = R.reshape(-1, 3); F = []
    for i in range(k - 1):
        for j in range(n):
            a, b = i * n + j, i * n + (j + 1) % n
            F += [[a, a + n, b], [b, a + n, b + n]]
    return V, np.array(F)


def seam_curve(mesh, y, zmax=-0.15, step=0.002, margin=0.012):
    """curva da costura nas costas: ponto mais exterior (z mínimo) em cada fatia de x, à altura y."""
    sec = mesh.section(plane_origin=[0, y, 0], plane_normal=[0, 1, 0])
    P = np.asarray(sec.vertices) if sec is not None else np.zeros((0, 3))
    P = P[P[:, 2] < zmax]
    xs = np.arange(P[:, 0].min() + margin, P[:, 0].max() - margin, step)
    out = []
    for x in xs:
        k = np.abs(P[:, 0] - x) < step
        if k.any(): out.append(P[k][np.argmin(P[k, 2])])
    c = np.array(out)
    # suavizar (média móvel) para não seguir o ruído da malha
    # curva lisa: polinómio em x ajustado ao ponto mais exterior, e encostada por fora à pele
    p = np.polyfit(c[:, 0], c[:, 2], 6); zf = np.polyval(p, c[:, 0])
    out = np.clip(zf - c[:, 2], 0, None)               # onde a pele está mais para fora que o ajuste
    from scipy.ndimage import maximum_filter1d, uniform_filter1d
    zf = zf - uniform_filter1d(maximum_filter1d(out, 25), 25)
    c = np.stack([c[:, 0], np.full(len(c), y), zf], 1)
    return c


def _along(curve, step):
    seg = np.linalg.norm(np.diff(curve, axis=0), axis=1); s = np.r_[0, np.cumsum(seg)]
    T = np.gradient(curve, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
    Nn = np.cross(T, [0, 1, 0]); Nn[Nn[:, 2] > 0] *= -1; Nn /= np.linalg.norm(Nn, axis=1, keepdims=True)
    at = lambda arr, t: np.stack([np.interp(t, s, arr[:, k]) for k in range(3)], 1)
    return s[-1], lambda t: (at(curve, t), at(T, t), at(Nn, t))


def _trim(mesh, c, end=0.012):
    """fica só com o troço virado para trás (sem dar a volta às bordas) e afasta das pontas."""
    _, _, tri = trimesh.proximity.closest_point(mesh, c)
    ok = mesh.face_normals[tri][:, 2] < -0.75
    # maior troço contínuo
    best, cur, bs = (0, 0), 0, 0
    for i, o_ in enumerate(np.r_[ok, False]):
        if o_: cur += 1
        else:
            if cur > best[1] - best[0]: best = (i - cur, i)
            cur = 0
    c = c[best[0]:best[1]]
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
    return c[(s > end) & (s < s[-1] - end)]


def costura(mesh, y, rows=(-0.0045, 0.0045), stitch=0.0040, gap=0.0016, r=0.00062, lift=0.0008):
    """vinco escuro na costura + duas linhas de pesponto; cada linha segue a pele à sua própria altura."""
    parts = []
    gc = _trim(mesh, seam_curve(mesh, y)); x0, x1 = gc[:, 0].min(), gc[:, 0].max()
    Lc, f = _along(gc, 0.003)
    tt = np.linspace(0, Lc, max(8, int(Lc / 0.003))); C, Tn, Nr = f(tt)
    ang = np.linspace(0, 2 * np.pi, 6, endpoint=False); rg = 0.0008
    R = np.array([C[i] + Nr[i] * 0.0004 + rg * (np.outer(np.cos(ang), Nr[i]) + np.outer(np.sin(ang), [0, 1, 0])) for i in range(len(C))])
    parts.append(("costura_vinco", shade(loft(R), 80), GROOVE))
    base = trimesh.creation.capsule(height=stitch - 2 * r, radius=r, count=[4, 3])
    pieces = []
    for dy in rows:
        rc = seam_curve(mesh, y + dy); rc = rc[(rc[:, 0] >= x0) & (rc[:, 0] <= x1)]
        Lr, g = _along(rc, 0.003)
        t = np.arange(stitch / 2, Lr - stitch / 2, stitch + gap); C, Tn, Nr = g(t)
        for c, tn, nr in zip(C, Tn, Nr):
            M = np.eye(4); bz = tn / np.linalg.norm(tn); by = np.array([0, 1.0, 0]); bx = np.cross(by, bz); bx /= np.linalg.norm(bx); by = np.cross(bz, bx)
            M[:3, :3] = np.stack([bx, by, bz], 1); M[:3, 3] = c + nr * lift
            p = base.copy(); p.apply_transform(M); pieces.append(p)
    parts.append(("costura_linha", shade(trimesh.util.concatenate(pieces), 80), THREAD))
    return parts
