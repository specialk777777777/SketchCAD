"""The finished model as something to look at on any screen, no CAD program needed:

.html  one self-contained web page (turn, zoom, change metal; works offline and with touch)
.glb   for Blender, Windows 3D Viewer, web shops, Android AR
.usdz  opens in 3D and AR on an iPhone or iPad straight from Files, Mail or Messages

Colours are the chosen metal; stones keep their own colour. Files are in real size.
"""
from __future__ import annotations

import base64
import json
import struct
import zipfile

import numpy as np

from .lighting import METALS
from .meshutil import shaded

FORMATS = {"html": "Web page (*.html)", "glb": "3D model for web and Android (*.glb)",
           "usdz": "3D model for iPhone and iPad (*.usdz)"}


MAX_TRIANGLES = 150_000      # a phone turns this smoothly; depth maps can have millions


def _thinned(v, f):
    """Fewer triangles where the surface is flat enough not to show (within 1/2000 of the size)."""
    from .relief import ReliefError, from_manifold, to_manifold
    try:
        m = to_manifold(v, f)
    except ReliefError:
        return v, f
    size = float(np.linalg.norm(np.ptp(v, 0)))
    for k in (2e-5, 5e-5, 1e-4, 2e-4, 5e-4):
        s = m.simplify(k * size)
        if s.num_tri() <= MAX_TRIANGLES:
            break
    return from_manifold(s)


def _parts(verts, faces, stones, metal):
    """[(name, vertices, faces, normals, colour, is stone)], centred, shading corners merged."""
    c = (verts.min(0) + verts.max(0)) / 2
    items = [("metal", verts, faces, METALS[metal][0], False)]
    by: dict = {}
    for s in stones or []:
        by.setdefault((s.gem, tuple(s.colour)), []).append(s)
    for (gem, col), ss in by.items():
        off = np.cumsum([0] + [len(s.verts) for s in ss])
        items.append((gem, np.concatenate([s.verts for s in ss]),
                      np.concatenate([s.faces + o for s, o in zip(ss, off)]), col, True))
    out = []
    for name, v, f, col, gem in items:
        cv, cf, cn = shaded(v, f, 8.0 if gem else 30.0)
        key = np.concatenate([np.round(cv, 6), np.round(cn, 3)], 1)
        _, first, inv = np.unique(key, axis=0, return_index=True, return_inverse=True)
        out.append((name, (cv[first] - c).astype(np.float32), inv.reshape(-1)[cf].astype(np.uint32),
                    cn[first].astype(np.float32), col, gem))
    return out


def write_glb(path, parts):
    """Binary glTF 2.0, in metres, Y up."""
    turn = lambda a: np.stack([a[:, 0], a[:, 2], -a[:, 1]], 1).astype("<f4")
    blob, views, acc, meshes, nodes, mats = bytearray(), [], [], [], [], []

    def put(a, target, **kw):
        views.append({"buffer": 0, "byteOffset": len(blob), "byteLength": a.nbytes, "target": target})
        blob.extend(a.tobytes())
        acc.append({"bufferView": len(views) - 1, "count": a.size if a.ndim == 1 else len(a), **kw})
        return len(acc) - 1
    for i, (name, v, f, n, col, gem) in enumerate(parts):
        p = turn(v) * np.float32(0.001)
        lin = [round(float(c) ** 2.2, 4) for c in col]
        a = {"POSITION": put(p, 34962, componentType=5126, type="VEC3", min=p.min(0).tolist(), max=p.max(0).tolist()),
             "NORMAL": put(turn(n), 34962, componentType=5126, type="VEC3")}
        idx = put(f.reshape(-1).astype("<u4"), 34963, componentType=5125, type="SCALAR")
        mats.append({"name": name, "pbrMetallicRoughness": {"baseColorFactor": [*lin, 0.8 if gem else 1.0],
                     "metallicFactor": 0.0 if gem else 1.0, "roughnessFactor": 0.03 if gem else 0.18},
                     **({"alphaMode": "BLEND"} if gem else {})})
        meshes.append({"name": name, "primitives": [{"attributes": a, "indices": idx, "material": i}]})
        nodes.append({"name": name, "mesh": i})
    js = {"asset": {"version": "2.0", "generator": "SketchCAD"}, "scene": 0, "scenes": [{"nodes": list(range(len(nodes)))}],
          "nodes": nodes, "meshes": meshes, "materials": mats, "accessors": acc, "bufferViews": views,
          "buffers": [{"byteLength": len(blob)}]}
    j = json.dumps(js, separators=(",", ":")).encode()
    j += b" " * (-len(j) % 4)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(j) + 8 + len(blob)))
        fh.write(struct.pack("<II", len(j), 0x4E4F534A) + j + struct.pack("<II", len(blob), 0x004E4942) + blob)


def write_usdz(path, parts):
    """USD in an uncompressed zip whose files start on 64-byte boundaries, as the format asks."""
    vec = lambda a: "[" + ",".join(f"({x:.6g},{y:.6g},{z:.6g})" for x, y, z in a) + "]"
    o = ['#usda 1.0\n(\n  defaultPrim = "Model"\n  metersPerUnit = 0.001\n  upAxis = "Y"\n)\ndef Xform "Model" (\n'
         '  kind = "component"\n)\n{']
    for i, (name, v, f, n, col, gem) in enumerate(parts):
        t = lambda a: np.stack([a[:, 0], a[:, 2], -a[:, 1]], 1)
        p = t(v)
        c = ", ".join(f"{float(x) ** 2.2:.4f}" for x in col)
        o.append(f'''  def Mesh "part{i}" (prepend apiSchemas = ["MaterialBindingAPI"])
  {{
    uniform bool doubleSided = 0
    uniform token subdivisionScheme = "none"
    float3[] extent = {vec([p.min(0), p.max(0)])}
    int[] faceVertexCounts = [{",".join(["3"] * len(f))}]
    int[] faceVertexIndices = [{",".join(map(str, f.reshape(-1).tolist()))}]
    point3f[] points = {vec(p)}
    normal3f[] normals = {vec(t(n))} (interpolation = "vertex")
    rel material:binding = </Model/mat{i}>
  }}
  def Material "mat{i}"
  {{
    token outputs:surface.connect = </Model/mat{i}/s.outputs:surface>
    def Shader "s"
    {{
      uniform token info:id = "UsdPreviewSurface"
      color3f inputs:diffuseColor = ({c})
      float inputs:metallic = {0 if gem else 1}
      float inputs:roughness = {0.03 if gem else 0.18}
      float inputs:opacity = {0.8 if gem else 1}
      token outputs:surface
    }}
  }}''')
    data = "\n".join(o + ["}\n"]).encode()
    zi = zipfile.ZipInfo("model.usda", (2020, 1, 1, 0, 0, 0))
    pad = -(30 + len(zi.filename) + 4) % 64               # header + name + our extra field's own header
    zi.extra = struct.pack("<HH", 0x1986, pad) + b"\0" * pad
    with zipfile.ZipFile(path, "w", zipfile.ZIP_STORED) as z:
        z.writestr(zi, data)


def write_html(path, parts, title, caption, metal):
    from html import escape
    b64 = lambda a: base64.b64encode(a.tobytes()).decode()
    data = [{"v": b64(v.astype("<f4")), "n": b64(n.astype("<f4")), "f": b64(f.astype("<u4")), "c": list(map(float, col)),
             "gem": gem} for _, v, f, n, col, gem in parts]
    size = float(np.linalg.norm(np.ptp(parts[0][1], axis=0)))
    html = _PAGE.replace("@TITLE@", escape(title)).replace("@CAPTION@", escape(caption))
    js = {"parts": data, "size": size, "metal": metal, "metals": {k: v[0] for k, v in METALS.items()}}
    html = html.replace("@DATA@", json.dumps(js).replace("</", "<\\/"))
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(html)


def export_view(path: str, verts, faces, stones=None, title="SketchCAD model", caption="",
                metal="18k yellow gold") -> None:
    if len(faces) > MAX_TRIANGLES:
        verts, faces = _thinned(verts, faces)
    parts = _parts(np.asarray(verts, float), np.asarray(faces, np.int64), stones, metal)
    low = path.lower()
    if low.endswith(".glb"):
        write_glb(path, parts)
    elif low.endswith(".usdz"):
        write_usdz(path, parts)
    elif low.endswith((".html", ".htm")):
        write_html(path, parts, title, caption, metal)
    else:
        raise ValueError("Shared 3D views are .html, .glb or .usdz")


_PAGE = r"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><title>@TITLE@</title>
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover">
<style>
html,body{margin:0;height:100%;background:#14171a;color:#ece7dc;font:15px/1.4 system-ui,sans-serif;overflow:hidden}
canvas{position:fixed;inset:0;width:100%;height:100%;touch-action:none;cursor:grab}
header{position:fixed;left:16px;top:calc(12px + env(safe-area-inset-top));pointer-events:none;right:16px}
h1{font-size:18px;margin:0}p{margin:2px 0;color:#b8b2a6}
footer{position:fixed;left:16px;bottom:calc(14px + env(safe-area-inset-bottom));display:flex;gap:10px;flex-wrap:wrap}
select,button{font:inherit;min-height:44px;padding:0 14px;color:#ece7dc;background:#262b30;border:1px solid #4a5158;border-radius:6px}
</style></head><body><canvas id="c"></canvas>
<header><h1>@TITLE@</h1><p>@CAPTION@</p><p id="err"></p></header>
<footer><select id="m" aria-label="Metal"></select><button id="spin">Spin</button><button id="home">Reset view</button></footer>
<script id="d" type="application/json">@DATA@</script><script>
const D=JSON.parse(document.getElementById('d').textContent),cv=document.getElementById('c'),
gl=cv.getContext('webgl2',{antialias:true});
if(!gl)document.getElementById('err').textContent='This browser has no WebGL 2, which the 3D view needs.';else{
const raw=s=>Uint8Array.from(atob(s),c=>c.charCodeAt(0)).buffer;
const sh=(t,s)=>{const x=gl.createShader(t);gl.shaderSource(x,s);gl.compileShader(x);return x};
const P=gl.createProgram();
gl.attachShader(P,sh(gl.VERTEX_SHADER,`#version 300 es
in vec3 p,n;uniform mat3 R;uniform vec3 T;uniform vec2 K;uniform float S;out vec3 N;
void main(){vec3 e=R*p+T;N=R*n;gl_Position=vec4(e.x*K.x,e.y*K.y,(-e.z-S*2.)*.25*1.,-e.z);
float a=S*.02,b=S*40.;gl_Position.z=(-e.z*(b+a)-2.*a*b)/(b-a);}`));
gl.attachShader(P,sh(gl.FRAGMENT_SHADER,`#version 300 es
precision highp float;in vec3 N;uniform vec3 C;uniform float G;out vec4 o;
void main(){vec3 n=normalize(N);vec3 r=reflect(vec3(0,0,-1),n);vec3 k=normalize(vec3(.5,.62,.6)),l=normalize(vec3(-.6,.2,.4));
float sky=.5+.5*r.y,d=max(dot(n,k),0.),h=pow(max(dot(r,k),0.),60.),m=pow(max(dot(r,l),0.),24.);
vec3 c=C*(.15+.45*d+.55*sky*sky)+vec3(1.,.95,.85)*(.9*h+.35*m);
if(G>.5){float f=pow(1.-abs(n.z),3.);vec3 q=refract(vec3(0,0,-1),n,.42);float s=.5+.5*sin(q.x*19.+q.y*23.);
c=C*(.25+.6*s*s+.4*sky)+vec3(1)*(h+.6*f+.4*m);}
o=vec4(min(c,1.),1.);}`));
gl.linkProgram(P);gl.useProgram(P);const U=n=>gl.getUniformLocation(P,n);
const M=D.parts.map(q=>{const a=gl.createVertexArray();gl.bindVertexArray(a);
for(const[n,k]of[['p','v'],['n','n']]){const b=gl.createBuffer(),i=gl.getAttribLocation(P,n);gl.bindBuffer(gl.ARRAY_BUFFER,b);
gl.bufferData(gl.ARRAY_BUFFER,raw(q[k]),gl.STATIC_DRAW);gl.enableVertexAttribArray(i);gl.vertexAttribPointer(i,3,gl.FLOAT,false,0,0);}
const f=raw(q.f);gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER,gl.createBuffer());gl.bufferData(gl.ELEMENT_ARRAY_BUFFER,f,gl.STATIC_DRAW);
return{a,c:q.gem?q.c:null,n:f.byteLength/4}});
const sel=document.getElementById('m');for(const k in D.metals)sel.add(new Option(k,k,false,k===D.metal));
let az,el,z,px,py,spin=false;const home=()=>{az=-.6;el=.45;z=1;px=py=0};home();
const draw=()=>{const s=Math.min(devicePixelRatio||1,2),w=cv.clientWidth*s|0,h=cv.clientHeight*s|0;
if(cv.width!==w||cv.height!==h){cv.width=w;cv.height=h}
gl.viewport(0,0,w,h);gl.clearColor(.078,.09,.102,1);gl.enable(gl.DEPTH_TEST);gl.clear(gl.COLOR_BUFFER_BIT|gl.DEPTH_BUFFER_BIT);
const a=Math.cos(az),b=Math.sin(az),c=Math.cos(el),d=Math.sin(el);
gl.uniformMatrix3fv(U('R'),false,[a,b*d,-b*c, -b,a*d,-a*c, 0,c,d]);
const F=3.2,A=w/h;gl.uniform3f(U('T'),px,py,-D.size*F*.62*Math.max(1,1/A)/z);gl.uniform1f(U('S'),D.size);
gl.uniform2f(U('K'),F/A,F);
for(const q of M){gl.bindVertexArray(q.a);gl.uniform3fv(U('C'),q.c||D.metals[sel.value]);gl.uniform1f(U('G'),q.c?1:0);
gl.drawElements(gl.TRIANGLES,q.n,gl.UNSIGNED_INT,0)}};
let due=false;const ask=()=>{if(!due){due=true;requestAnimationFrame(()=>{due=false;if(spin){az+=.008;ask()}draw()})}};
const T=new Map();const two=()=>{const[a,b]=[...T.values()];return{d:Math.hypot(a.x-b.x,a.y-b.y),x:(a.x+b.x)/2,y:(a.y+b.y)/2}};
cv.onpointerdown=e=>{cv.setPointerCapture(e.pointerId);T.set(e.pointerId,{x:e.clientX,y:e.clientY})};
cv.onpointerup=cv.onpointercancel=e=>T.delete(e.pointerId);
cv.onpointermove=e=>{const o=T.get(e.pointerId);if(!o)return;const was=T.size>1?two():null,dx=e.clientX-o.x,dy=e.clientY-o.y;
T.set(e.pointerId,{x:e.clientX,y:e.clientY});const u=D.size*1.25/z/cv.clientHeight;
if(was){const n=two();zoom(n.d/Math.max(was.d,1));px+=(n.x-was.x)*u;py-=(n.y-was.y)*u}
else if(e.shiftKey||e.buttons===4){px+=dx*u;py-=dy*u}else{az+=dx*.009;el=Math.max(-1.57,Math.min(1.57,el+dy*.009))}ask()};
const zoom=k=>{z=Math.max(.3,Math.min(20,z*k))};
cv.addEventListener('wheel',e=>{e.preventDefault();zoom(Math.exp(-e.deltaY*.0012));ask()},{passive:false});
document.getElementById('home').onclick=()=>{home();ask()};document.getElementById('spin').onclick=()=>{spin=!spin;ask()};
sel.onchange=ask;addEventListener('resize',ask);ask();}
</script></body></html>
"""
