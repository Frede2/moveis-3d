"""Cadeira de escritório em pele + alumínio polido (Meshy 7.1, 3 fotos: frente 3/4, lado, trás 3/4).
Medidas da ficha (cadeiraspro.pt, Peroni): assento 48,5 x 45 cm, altura assento 45,5-54, encosto 73 cm.
Passos: escala para altura total H_REAL, centra a base no chão, reduz faces mantendo UVs,
pele um pouco menos rosada, alumínio mais polido (roughness baixa nas zonas metálicas)."""
import io, os, subprocess, sys
import numpy as np
import trimesh
from PIL import Image
from trimesh.visual import TextureVisuals
from trimesh.visual.material import PBRMaterial

H_REAL = float(os.environ.get("H_REAL", 1.27))
FACES = int(os.environ.get("FACES", 150000))
OUT = os.environ.get("OUT", "cadeira")

src = trimesh.load("in.glb")
g = list(src.geometry.values())[0]
g.apply_transform(src.graph[src.graph.nodes_geometry[0]][0])
mat = g.visual.material

if not os.path.exists(f"dec_{FACES}.obj"):
    g.export("full.obj")
    code = f"""
import pymeshlab
ms=pymeshlab.MeshSet(); ms.load_new_mesh('full.obj')
ms.meshing_decimation_quadric_edge_collapse_with_texture(targetfacenum={FACES}, preserveboundary=True, boundaryweight=2.0, qualitythr=0.4, extratcoordw=1.0, planarquadric=True)
ms.save_current_mesh('dec_{FACES}.obj'); print('decimated', ms.current_mesh().face_number())
"""
    subprocess.run([sys.executable, "-c", code], check=True, stderr=subprocess.DEVNULL)

m = trimesh.load(f"dec_{FACES}.obj", process=False)
if isinstance(m, trimesh.Scene):
    m = list(m.geometry.values())[0]
v = m.vertices
ymin = v[:, 1].min()
m.apply_translation([0, -ymin, 0])
m.apply_scale(H_REAL / m.extents[1])
# centrar no eixo da coluna (fatia 0.18-0.26 m = pistão da IA)
k = (m.vertices[:, 1] > 0.18) & (m.vertices[:, 1] < 0.26)
lo, hi = m.vertices[k][:, [0, 2]].min(0), m.vertices[k][:, [0, 2]].max(0)
cx, cz = (lo + hi) / 2
m.apply_translation([-cx, 0, -cz])
# cortar a base gerada pela IA (alumínio ondulado) abaixo do mecanismo
CUT = float(os.environ.get("CUT", 0.283))
keep = m.triangles_center[:, 1] > CUT
m.update_faces(keep); m.remove_unreferenced_vertices()
uv = m.visual.uv.copy()

# textures
bc = np.asarray(mat.baseColorTexture.convert("RGB")).astype(np.float32)
mr = np.asarray(mat.metallicRoughnessTexture.convert("RGB")).astype(np.float32)
metal = mr[..., 2] > 127
leather = (~metal) & (bc.mean(-1) > 120)
lum = bc.mean(-1, keepdims=True)
bc2 = np.where(leather[..., None], (lum + (bc - lum) * 0.6) * 0.88, bc)        # menos rosado
shell = (~metal) & (bc.mean(-1) > 40) & (bc.mean(-1) < 110)
bc2 = np.where(shell[..., None], bc2 * 1.3, bc2)                      # costas cinza-antracite, não preto
mr2 = mr.copy()
mr2[..., 1] = np.where(metal, 51, mr[..., 1])   # alumínio da IA (braços) acetinado: esconde ondulações


def jpg(arr, q, size=None):
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    if size: im = im.resize((size, size), Image.LANCZOS)
    b = io.BytesIO(); im.save(b, "JPEG", quality=q); b.seek(0)
    out = Image.open(b); out.load(); out.format = "JPEG"; return out


TEX = int(os.environ.get("TEX", 2048))
M = PBRMaterial(name="pele_aluminio", baseColorTexture=jpg(bc2, 88, TEX),
                normalTexture=jpg(np.asarray(mat.normalTexture.convert("RGB")), 90, TEX),
                metallicRoughnessTexture=jpg(mr2, 90, TEX // 2), metallicFactor=1.0, roughnessFactor=1.0)
m.visual = TextureVisuals(uv=uv, material=M)
from base_estrela import build_base
sc = trimesh.Scene(); sc.add_geometry(m, node_name="cadeira", geom_name="cadeira")
for name, part, pm in build_base(top=CUT + 0.02):
    part.visual = TextureVisuals(material=pm)
    sc.add_geometry(part, node_name=name, geom_name=name)
sc.export(OUT + ".glb")
print(OUT, "extents (m):", np.round(sc.extents, 3), "tris:", sum(len(x.faces) for x in sc.geometry.values()), round(os.path.getsize(OUT + ".glb") / 1e6, 2), "MB")
