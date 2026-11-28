"""Junta NORMAL (normais suaves) às primitivas de um .glb que não as têm, sem mexer no resto
(extensões de vidro/sheen, animações, materiais ficam iguais).
Sem normais, o visualizador pinta cada triângulo plano -> superfícies "lascadas" nas peças da IA.
Por omissão só trata primitivas com textura e muitas faces (malhas orgânicas da Meshy);
--all trata todas (cuidado com caixas: cantos ficam arredondados na luz).
Uso: python3 add_normals.py in.glb out.glb [--all] [--min-verts N]"""
import json, struct, sys
import numpy as np
from scipy.spatial import cKDTree

CT = {5120: np.int8, 5121: np.uint8, 5122: np.int16, 5123: np.uint16, 5125: np.uint32, 5126: np.float32}
NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}


def main(src, dst, all_=False, min_verts=3000):
    d = open(src, "rb").read()
    jl = struct.unpack("<I", d[12:16])[0]
    js = json.loads(d[20:20 + jl])
    bl = struct.unpack("<I", d[20 + jl:24 + jl])[0]
    bin_ = bytearray(d[28 + jl:28 + jl + bl])

    def read(ai):
        a = js["accessors"][ai]; bv = js["bufferViews"][a["bufferView"]]
        dt = CT[a["componentType"]]; n = NC[a["type"]]
        off = bv.get("byteOffset", 0) + a.get("byteOffset", 0)
        stride = bv.get("byteStride", 0)
        if stride and stride != np.dtype(dt).itemsize * n:
            raw = np.frombuffer(bytes(bin_), np.uint8, count=stride * a["count"], offset=off).reshape(-1, stride)
            return raw[:, :np.dtype(dt).itemsize * n].copy().view(dt).reshape(-1, n)
        return np.frombuffer(bytes(bin_), dt, count=a["count"] * n, offset=off).reshape(-1, n)

    done = 0
    for mesh in js["meshes"]:
        for p in mesh["primitives"]:
            at = p["attributes"]
            if "NORMAL" in at or p.get("mode", 4) != 4:
                continue
            P = read(at["POSITION"]).astype(np.float64)
            if not all_ and ("TEXCOORD_0" not in at or len(P) < min_verts):
                continue
            F = read(p["indices"]).reshape(-1, 3).astype(np.int64) if "indices" in p else np.arange(len(P)).reshape(-1, 3)
            # soldar por posição (costuras de UV) e somar normais das faces ponderadas pela área
            _, inv = np.unique(np.round(P, 6), axis=0, return_inverse=True); inv = inv.ravel()
            fn = np.cross(P[F[:, 1]] - P[F[:, 0]], P[F[:, 2]] - P[F[:, 0]])
            acc = np.zeros((inv.max() + 1, 3))
            for k in range(3):
                np.add.at(acc, inv[F[:, k]], fn)
            N = acc[inv]; N /= np.maximum(np.linalg.norm(N, axis=1, keepdims=True), 1e-12)
            data = N.astype(np.float32).tobytes()
            while len(bin_) % 4: bin_.append(0)
            js["bufferViews"].append({"buffer": 0, "byteOffset": len(bin_), "byteLength": len(data), "target": 34962})
            bin_ += data
            js["accessors"].append({"bufferView": len(js["bufferViews"]) - 1, "componentType": 5126, "count": len(N), "type": "VEC3"})
            at["NORMAL"] = len(js["accessors"]) - 1
            done += 1
    while len(bin_) % 4: bin_.append(0)
    js["buffers"][0]["byteLength"] = len(bin_)
    jb = json.dumps(js, separators=(",", ":")).encode(); jb += b" " * ((4 - len(jb) % 4) % 4)
    out = struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(jb) + 8 + len(bin_)) + struct.pack("<I4s", len(jb), b"JSON") + jb + struct.pack("<I4s", len(bin_), b"BIN\x00") + bytes(bin_)
    open(dst, "wb").write(out)
    print(dst, "primitivas com normais novas:", done)


if __name__ == "__main__":
    a = sys.argv[1:]
    mv = int(a[a.index("--min-verts") + 1]) if "--min-verts" in a else 3000
    main(a[0], a[1], "--all" in a, mv)
