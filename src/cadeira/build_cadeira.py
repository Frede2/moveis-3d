"""Cadeira de escritório em pele + alumínio polido (Meshy 7.1, 3 fotos: frente 3/4, lado, trás 3/4).
Medidas da ficha (cadeiraspro.pt, Peroni): assento 48,5 x 45 cm, altura assento 45,5-54, encosto 73 cm.
v2 (depois do teste no telemóvel):
 - NORMAIS suaves exportadas (sem elas o visualizador pinta cada triângulo plano = "lascas")
 - menos redução de faces + alisamento Taubin leve (tira o ruído sem encolher a forma)
 - sem o normal map da Meshy (foi feito para a malha original e não encaixa na reduzida)
 - base/rodízios refeitos com secções suaves; assento descido para a altura média."""
import io, os, subprocess, sys
import numpy as np
import trimesh
from PIL import Image
from scipy.spatial import cKDTree
from trimesh.visual import TextureVisuals
from trimesh.visual.material import PBRMaterial

H_MAX = 1.27          # altura total com o assento no máximo (54 cm); encosto 73 cm acima do assento
DROP = float(os.environ.get("DROP", 0.04))   # assento ~50 cm (meio do curso 45,5-54)
FACES = int(os.environ.get("FACES", 200000))
SMOOTH = int(os.environ.get("SMOOTH", 6))
USE_NMAP = os.environ.get("NMAP", "0") == "1"
TEX = int(os.environ.get("TEX", 2048))
OUT = os.environ.get("OUT", "cadeira")

src = trimesh.load("in.glb")
g = list(src.geometry.values())[0]
g.apply_transform(src.graph[src.graph.nodes_geometry[0]][0])
mat = g.visual.material

dec = f"dec_{FACES}_s{SMOOTH}_p{os.environ.get('PRES','1')}.obj"
if not os.path.exists(dec):
    if not os.path.exists("full.obj"):
        g.export("full.obj")
    code = f"""
import pymeshlab
ms=pymeshlab.MeshSet(); ms.load_new_mesh('full.obj')
ms.meshing_decimation_quadric_edge_collapse_with_texture(targetfacenum={FACES}, preserveboundary={os.environ.get("PRES","1")=="1"}, boundaryweight=2.0, qualitythr=0.6, extratcoordw=1.0, planarquadric=True)
if {SMOOTH}: ms.apply_coord_taubin_smoothing(lambda_=0.5, mu=-0.53, stepsmoothnum={SMOOTH})
ms.save_current_mesh('{dec}'); print('decimated', ms.current_mesh().face_number())
"""
    subprocess.run([sys.executable, "-c", code], check=True, stderr=subprocess.DEVNULL)

m = trimesh.load(dec, process=False)
if isinstance(m, trimesh.Scene):
    m = list(m.geometry.values())[0]
m.apply_translation([0, -m.vertices[:, 1].min(), 0])
m.apply_scale(H_MAX / m.extents[1])
k = (m.vertices[:, 1] > 0.18) & (m.vertices[:, 1] < 0.26)          # pistão da IA -> eixo
lo, hi = m.vertices[k][:, [0, 2]].min(0), m.vertices[k][:, [0, 2]].max(0)
m.apply_translation([-(lo[0] + hi[0]) / 2, 0, -(lo[1] + hi[1]) / 2])
CUT = 0.283
m.update_faces(m.triangles_center[:, 1] > CUT); m.remove_unreferenced_vertices()
m.apply_translation([0, -DROP, 0])
uv = m.visual.uv.copy()

# --- corrigir a geometria da IA nas costas (coordenadas finais, DROP=0.04) ---
SEAM_Y = 1.047
w = trimesh.Trimesh(m.vertices.copy(), m.faces.copy(), process=False); w.merge_vertices(merge_tex=True, merge_norm=True)
idx = cKDTree(w.vertices).query(m.vertices)[1]
V = w.vertices.copy()
# alisar o relevo irregular da costura: membrana (Laplace) resolvida de uma vez, presa à pele à volta
import scipy.sparse as sp, scipy.sparse.linalg as spl
def z_ref(x, y):
    return -0.234 - 0.4 * (y - 0.55) + 0.032 * (x / 0.15) ** 2
band = (np.abs(V[:, 1] - 1.05) < 0.032) & (V[:, 2] < -0.15) & (np.abs(V[:, 0]) < 0.175) & (w.vertex_normals[:, 2] < -0.3)
E = w.edges_unique
A = sp.coo_matrix((np.ones(len(E) * 2), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(len(V), len(V))).tocsr()
Dg = sp.diags(np.asarray(A.sum(1)).ravel())
L = (Dg - A).tocsr()
f = np.where(band)[0]; bnd = np.where(~band)[0]
Lff = L[f][:, f]; rhs = -L[f][:, bnd] @ V[bnd]
V[f] = np.stack([spl.spsolve(Lff.tocsc(), rhs[:, k]) for k in range(3)], 1)
# vinco real da costura: as duas peças de pele "almofadam" e a costura afunda ~1,5 mm
w.vertices = V
nz = w.vertex_normals
dent = 0.0016 * np.exp(-((V[:, 1] - SEAM_Y) / 0.0045) ** 2) * band * np.clip((0.17 - np.abs(V[:, 0])) / 0.04, 0, 1)
V = V - nz * dent[:, None]
flat = np.zeros(len(V), bool)
w.vertices = V
m.vertices = V[idx]
print("placa achatada:", int(flat.sum()), "vértices; costura alisada:", int(band.sum()))

# normais suaves: calcula numa cópia soldada por posição (ignora as costuras de UV) e devolve a cada vértice
normals = w.vertex_normals[idx]
import detalhes
cut_sup = detalhes.inside_bracket(m.triangles_center)
m.update_faces(~cut_sup)
print("faces apagadas no lugar do suporte:", int(cut_sup.sum()))

# texturas
bc = np.asarray(mat.baseColorTexture.convert("RGB")).astype(np.float32)
mr = np.asarray(mat.metallicRoughnessTexture.convert("RGB")).astype(np.float32)
metal = mr[..., 2] > 127
leather = (~metal) & (bc.mean(-1) > 120)
lum = bc.mean(-1, keepdims=True)
bc2 = np.where(leather[..., None], (lum + (bc - lum) * 0.6) * 0.88, bc)          # pele cinza quente, menos rosada
shell = (~metal) & (bc.mean(-1) > 40) & (bc.mean(-1) < 110)
bc2 = np.where(shell[..., None], bc2 * 1.3, bc2)                                  # costas antracite
# limpar salpicos: pele clara isolada no meio da antracite (bordas do encosto) e vice-versa
from scipy.ndimage import uniform_filter
K = int(os.environ.get("CLEAN", 21))
frac = uniform_filter(shell.astype(np.float32), K)
shell_col = np.stack([uniform_filter(bc2[..., c] * shell, K) for c in range(3)], -1) / np.maximum(frac, 1e-3)[..., None]
leath_col = np.stack([uniform_filter(bc2[..., c] * leather, K) for c in range(3)], -1) / np.maximum(uniform_filter(leather.astype(np.float32), K), 1e-3)[..., None]
to_shell = leather & (frac > 0.55)
to_leath = shell & (frac < 0.30)
bc2 = np.where(to_shell[..., None], shell_col, bc2)
bc2 = np.where(to_leath[..., None], leath_col, bc2)
print("salpicos corrigidos:", int(to_shell.sum()), int(to_leath.sum()))
# pintar a faixa da costura das costas com a cor antracite (o vinco e os pontos são geometria)
from PIL import ImageDraw
SY = SEAM_Y
fc = m.triangles_center
band = (np.abs(fc[:, 1] - 1.05) < 0.03) & (fc[:, 2] < -0.15) & (m.face_normals[:, 2] < -0.3)
mask_img = Image.new("L", (bc2.shape[1], bc2.shape[0]), 0); dr = ImageDraw.Draw(mask_img)
Hh, Ww = bc2.shape[:2]
for f in m.faces[band]:
    t = m.visual.uv[f]; dr.polygon([(u * (Ww - 1), (1 - v) * (Hh - 1)) for u, v in t], fill=255)
bm = np.asarray(mask_img) > 0
if bm.any():
    ref = shell & ~bm
    col = np.median(bc2[ref][::50], axis=0)
    bc2[bm] = col
    print("faixa da costura repintada:", int(bm.sum()), "px")
mr2 = mr.copy()
mr2[..., 1] = np.where(metal, 51, np.clip(mr[..., 1], 70, 150))                  # alumínio acetinado; pele semi-mate


def jpg(arr, q, size=None):
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if size: im = im.resize((size, size), Image.LANCZOS)
    b = io.BytesIO(); im.save(b, "JPEG", quality=q); b.seek(0)
    out = Image.open(b); out.load(); out.format = "JPEG"; return out


kw = dict(name="pele_aluminio", baseColorTexture=jpg(bc2, 88, TEX), metallicRoughnessTexture=jpg(mr2, 90, TEX // 2),
          metallicFactor=1.0, roughnessFactor=1.0)
if USE_NMAP:
    kw["normalTexture"] = jpg(np.asarray(mat.normalTexture.convert("RGB")), 90, TEX)
m.visual = TextureVisuals(uv=uv, material=PBRMaterial(**kw))
m.vertex_normals = normals

from base_estrela import build_base
import detalhes
sw = trimesh.Trimesh(m.vertices, m.faces, process=False)
extra = detalhes.suporte() + detalhes.costura(sw, SEAM_Y)
sc = trimesh.Scene(); sc.add_geometry(m, node_name="cadeira", geom_name="cadeira")
for name, part, pm in build_base(top=CUT - DROP + 0.02) + extra:
    vn = part.vertex_normals.copy()
    part.visual = TextureVisuals(material=pm); part.vertex_normals = vn
    sc.add_geometry(part, node_name=name, geom_name=name)
sc.export(OUT + ".glb", include_normals=True)
print(OUT, "extents (m):", np.round(sc.extents, 3), "tris:", sum(len(x.faces) for x in sc.geometry.values()),
      round(os.path.getsize(OUT + ".glb") / 1e6, 2), "MB")
