"""
generate_twin.py  — Blender 5.1 compatible
Run: blender --background --python generate_twin.py
OR paste into Blender Scripting tab and press Run.
"""
import bpy, math, random

# Clear scene
bpy.ops.object.select_all(action='SELECT')
bpy.ops.object.delete()

# ── Materials (use named sockets — works Blender 3.x through 5.x) ──────────
def mat(name, r, g, b, alpha=1.0, emit=0.0):
    m = bpy.data.materials.new(name)
    # Blender 5.1: use_nodes deprecated — node-based materials are default
    if hasattr(m, 'use_nodes'):
        m.use_nodes = True
    nodes = m.node_tree.nodes
    p = next((n for n in nodes if n.type == 'BSDF_PRINCIPLED'), None)
    if p is None:
        return m
    def si(key, val):
        if key in p.inputs:
            p.inputs[key].default_value = val
    si('Base Color',        (r, g, b, 1))
    si('Metallic',          0.0)
    si('Roughness',         0.25)
    si('Alpha',             alpha)
    si('Emission Strength', emit)
    si('Emission Color',    (r * min(emit,1), g * min(emit,1), b * min(emit,1), 1))
    if alpha < 1.0:
        m.blend_method = 'BLEND'
        # shadow_method removed in Blender 5 — skip
        if hasattr(m, 'shadow_method'):
            m.shadow_method = 'NONE'
    return m

M_BODY   = mat('Body',   0.88, 0.92, 0.96, alpha=0.18)
M_HEART  = mat('Heart',  0.75, 0.08, 0.08, emit=0.8)
M_LIVER  = mat('Liver',  0.48, 0.18, 0.04)
M_KIDNEY = mat('Kidney', 0.42, 0.16, 0.04)
M_LUNG   = mat('Lung',   0.85, 0.40, 0.38, alpha=0.85)
M_BOWEL  = mat('Bowel',  0.82, 0.52, 0.38)
M_ART    = mat('Artery', 0.75, 0.08, 0.08)
M_VEIN   = mat('Vein',   0.12, 0.22, 0.82)
M_GLAND  = mat('Gland',  0.90, 0.72, 0.10)

# ── Helper: add scaled sphere ──────────────────────────────────────────────
def S(name, loc, sx, sy, sz, m):
    bpy.ops.mesh.primitive_uv_sphere_add(radius=1, location=loc, segments=32, ring_count=24)
    o = bpy.context.active_object
    o.name = name
    o.data.name = name   # ← CRITICAL: names the mesh data so GLTF exports correctly
    o.scale = (sx, sy, sz)
    o.data.materials.clear()
    o.data.materials.append(m)
    bpy.ops.object.shade_smooth()
    return o

# ── BODY SHELL ─────────────────────────────────────────────────────────────
S("Head",    ( 0.00, 0.00, 1.84), 0.130,0.130,0.155, M_BODY)
S("Neck",    ( 0.00, 0.00, 1.63), 0.068,0.065,0.095, M_BODY)
S("Chest",   ( 0.00, 0.00, 1.38), 0.240,0.135,0.220, M_BODY)
S("Abdomen", ( 0.00, 0.00, 1.10), 0.215,0.130,0.190, M_BODY)
S("Hips",    ( 0.00, 0.00, 0.83), 0.235,0.135,0.200, M_BODY)
for s in (-1,1):
    S(f"UA{s}", (s*0.34, 0, 1.54), 0.068,0.068,0.200, M_BODY)
    S(f"LA{s}", (s*0.40, 0, 1.18), 0.058,0.058,0.175, M_BODY)
    S(f"Hd{s}", (s*0.44, 0, 0.90), 0.058,0.040,0.075, M_BODY)
    S(f"UL{s}", (s*0.12, 0, 0.53), 0.100,0.095,0.250, M_BODY)
    S(f"LL{s}", (s*0.13, 0, 0.05), 0.082,0.078,0.225, M_BODY)
    S(f"Ft{s}", (s*0.13, 0.05,-0.22), 0.078,0.120,0.060, M_BODY)

# ── ORGANS ─────────────────────────────────────────────────────────────────
S("Heart",   (-0.05,-0.08, 1.38), 0.072,0.088,0.072, M_HEART)
S("HeartR",  ( 0.04,-0.07, 1.40), 0.062,0.078,0.062, M_HEART)
S("LungL",   (-0.14,-0.05, 1.37), 0.105,0.086,0.195, M_LUNG)
S("LungR",   ( 0.14,-0.05, 1.37), 0.105,0.086,0.195, M_LUNG)
S("Liver",   ( 0.10,-0.06, 1.15), 0.185,0.102,0.128, M_LIVER)
S("Stomach", (-0.10,-0.06, 1.10), 0.085,0.078,0.082, M_BOWEL)
S("KidL",    (-0.15,-0.09, 1.02), 0.052,0.038,0.078, M_KIDNEY)
S("KidR",    ( 0.15,-0.09, 1.02), 0.052,0.038,0.078, M_KIDNEY)
# Glands (yellow, neck area)
S("GlandL",  (-0.06,-0.04, 1.60), 0.028,0.022,0.022, M_GLAND)
S("GlandR",  ( 0.06,-0.04, 1.60), 0.028,0.022,0.022, M_GLAND)
# Intestines coil
for i in range(24):
    a = i/24*math.pi*4.5
    ri = 0.095 - i*0.002
    S(f"Bwl{i}", (math.cos(a)*ri, -0.05, 0.90-(i//6)*0.052+math.sin(a)*0.028),
      0.038,0.032,0.038, M_BOWEL)

# ── VESSEL CURVES ──────────────────────────────────────────────────────────
def V(name, pts, radius, m):
    c = bpy.data.curves.new(name,'CURVE')
    c.dimensions='3D'; c.bevel_depth=radius; c.bevel_resolution=5
    c.use_fill_caps=True
    sp = c.splines.new('BEZIER')
    sp.bezier_points.add(len(pts)-1)
    for i,p in enumerate(pts):
        b=sp.bezier_points[i]; b.co=p
        b.handle_left_type='AUTO'; b.handle_right_type='AUTO'
    o=bpy.data.objects.new(name,c)
    bpy.context.collection.objects.link(o)
    o.data.materials.append(m)
    return o

# Major vessels
V("Aorta",[[0,-0.09,1.36],[0,-0.11,1.50],[0.04,-0.11,1.58],
           [0,-0.10,1.65],[0,-0.09,1.42],[0,-0.06,1.20],
           [0,-0.02,0.90],[0,0.01,0.60],[0,0.02,0.20]], 0.020, M_ART)
V("VenaCava",[[0.03,-0.08,0.20],[0.03,-0.04,0.50],[0.03,-0.02,0.82],
              [0.03,-0.05,1.12],[0.03,-0.09,1.36],[0.03,-0.11,1.54]], 0.018, M_VEIN)
V("AorticArch",[[0,-0.09,1.60],[-0.04,-0.10,1.66],[-0.04,-0.10,2.10],
                [0,-0.08,2.20]], 0.013, M_ART)

for s in (-1,1):
    # Subclavian
    V(f"SCA{s}",[(0,-0.09,1.57),(s*0.14,-0.09,1.60),(s*0.30,-0.07,1.54),
                 (s*0.40,-0.05,1.38),(s*0.44,-0.03,1.20),(s*0.44,-0.01,0.92)], 0.010, M_ART)
    V(f"SCV{s}",[(s*0.03,-0.08,1.55),(s*0.16,-0.08,1.58),(s*0.32,-0.06,1.52),
                 (s*0.42,-0.04,1.36),(s*0.46,-0.02,1.18),(s*0.46,0.00,0.90)], 0.009, M_VEIN)
    # Iliac
    V(f"ILA{s}",[(0,-0.02,0.72),(s*0.06,0.00,0.60),(s*0.11,0.02,0.45),
                 (s*0.13,0.02,0.20),(s*0.13,0.02,-0.12)], 0.013, M_ART)
    V(f"ILV{s}",[(s*0.03,-0.01,0.70),(s*0.08,0.01,0.58),(s*0.13,0.02,0.43),
                 (s*0.15,0.02,0.18),(s*0.15,0.02,-0.14)], 0.011, M_VEIN)
    # Forearm branches
    V(f"FGA{s}",[(s*0.44,-0.02,1.18),(s*0.46,-0.01,1.05),(s*0.50,0.00,0.94)], 0.007, M_ART)
    V(f"FGV{s}",[(s*0.46,-0.01,1.16),(s*0.48,0.00,1.04),(s*0.52,0.01,0.93)], 0.006, M_VEIN)

# Fine capillaries
random.seed(7)
for i in range(45):
    s = 1 if random.random()>0.5 else -1
    y0 = 0.85 + random.random()*0.85
    x0 = s*random.uniform(0.02,0.22)
    x1 = x0 + s*random.uniform(0.06,0.18)
    m2 = M_VEIN if random.random()>0.4 else M_ART
    V(f"Cap{i}",[(x0,-0.06,y0),
                 (x0+s*0.04,-0.04,y0+random.uniform(-0.12,0.12)),
                 (x1,-0.02,y0+random.uniform(-0.18,0.18))],
      random.uniform(0.003,0.007), m2)

# ── EXPORT ─────────────────────────────────────────────────────────────────
OUT = r"F:\Sem 6\Deep Learning\Tutorial\Digital_Twin_project\human_twin.glb"
bpy.ops.export_scene.gltf(
    filepath=OUT,
    export_format='GLB',
    export_materials='EXPORT',
    export_animations=False,
    export_cameras=False,
    export_lights=False
)
print(f"\n✅  Exported → {OUT}\n")
