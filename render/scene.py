"""Whale-eye ocean scene, in the whale's own frame: the water streams past at SPEED.
Every frame is a pure function of time, so frames can render in any order on any machine."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bpy, numpy as np, whale
from mathutils import Vector
SPEED, BEAM_STEPS, FAR = 1.5, 5, 42.
SUN = Vector((.30, .62, .72)).normalized()                       # toward the sun, under water
h = Vector((SUN.x, SUN.y))*1.333; AIR = Vector((h.x, h.y, max(1-h.length_squared, .02)**.5)).normalized()
SIGMA = (.105, .030, .021)                                       # absorption per metre, red dies first

bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene

class G:                                                          # tiny node-graph helper
    def __init__(s, nt): s.nt, s.N, s.L = nt, nt.nodes, nt.links
    def put(s, sock, v):
        if hasattr(v, "links"): s.L.new(v, sock)
        elif v is not None: sock.default_value = v
    def m(s, op, a, b=None, clamp=False):
        n = s.N.new("ShaderNodeMath"); n.operation, n.use_clamp = op, clamp
        s.put(n.inputs[0], a); s.put(n.inputs[1], b); return n.outputs[0]
    def v(s, op, a, b=None, scale=None):
        n = s.N.new("ShaderNodeVectorMath"); n.operation = op
        s.put(n.inputs[0], a); s.put(n.inputs[1], b)
        if scale is not None: s.put(n.inputs["Scale"], scale)
        return n.outputs["Value" if op == "DOT_PRODUCT" else "Vector"]
    def ramp(s, f, stops):
        n = s.N.new("ShaderNodeValToRGB"); s.L.new(f, n.inputs[0]); e = n.color_ramp.elements
        while len(e) < len(stops): e.new(.5)
        for k, (p, c) in zip(e, stops): k.position, k.color = p, (*c, 1)
        return n.outputs[0]
    def xyz(s, v): n = s.N.new("ShaderNodeSeparateXYZ"); s.L.new(v, n.inputs[0]); return n.outputs
    def vec(s, *c):
        n = s.N.new("ShaderNodeCombineXYZ"); [s.put(i, x) for i, x in zip(n.inputs, c)]; return n.outputs[0]
    def node(s, kind, out=0, **kw):
        n = s.N.new("ShaderNode"+kind)
        for k, x in kw.items():
            if k in n.inputs: s.put(n.inputs[k], x)
            else: setattr(n, k, x)
        return n.outputs[out]

CLOCKS, EYES = [], []
def clock(g):
    v = g.N.new("ShaderNodeValue"); CLOCKS.append(v.outputs[0]); return v.outputs[0]
def drift(g, p):
    """Position relative to the moving water."""
    return g.v("ADD", p, g.vec(0., g.m("MULTIPLY", clock(g), SPEED), 0.))
def along_sun(g, p, evolve):
    """Slide a point up the sun direction to the surface, so patterns project as shafts."""
    c = g.xyz(p); return g.vec(g.m("SUBTRACT", c[0], g.m("MULTIPLY", c[2], SUN.x/SUN.z)), g.m("SUBTRACT", c[1], g.m("MULTIPLY", c[2], SUN.y/SUN.z)), g.m("MULTIPLY", clock(g), evolve))
def beams(g, d, dist):
    """Sun shafts: stochastic march through the light field; antialiasing samples average it out."""
    eye = g.N.new("ShaderNodeCombineXYZ"); EYES.append(eye); lp = g.node("LightPath", "Is Camera Ray")
    rnd = g.node("TexWhiteNoise", "Value", Vector=g.v("SCALE", g.node("TexCoord", "Window"), scale=9173.)); tot = None
    dist = g.m("MINIMUM", dist, FAR); step = g.m("DIVIDE", dist, float(BEAM_STEPS))
    for i in range(BEAM_STEPS):
        r = g.m("MULTIPLY", g.m("ADD", rnd, float(i)), step); p = g.v("ADD", eye.outputs[0], g.v("SCALE", d, scale=r))
        n = g.node("TexNoise", 0, Vector=along_sun(g, drift(g, p), .22), Scale=.42, Detail=2., Roughness=.55)
        n = g.m("POWER", g.m("MULTIPLY", g.m("SUBTRACT", n, .47), 4.2, True), 1.6)
        n = g.m("MULTIPLY", n, g.m("EXPONENT", g.m("ADD", g.m("MULTIPLY", r, -.050), g.m("MULTIPLY", g.xyz(p)[2], .055))))
        tot = n if tot is None else g.m("ADD", tot, n)
    ph = g.m("ADD", .25, g.m("POWER", g.m("MAXIMUM", g.v("DOT_PRODUCT", d, tuple(SUN)), 0.), 2.5))
    return g.v("SCALE", (.017, .052, .058), scale=g.m("MULTIPLY", g.m("MULTIPLY", g.m("MULTIPLY", tot, step), ph), lp))

def fog(g, d):
    """Colour of light scattered toward the eye by open water in direction d."""
    base = g.ramp(g.m("ADD", g.m("MULTIPLY", g.xyz(d)[2], .5), .5),
                  [(.0, (.0006, .006, .020)), (.38, (.002, .030, .075)), (.55, (.006, .085, .160)), (.8, (.030, .240, .340))])
    glow = g.m("POWER", g.m("MAXIMUM", g.v("DOT_PRODUCT", d, tuple(SUN)), 0.), 7.)
    return g.v("ADD", base, g.v("SCALE", (.10, .36, .40), scale=glow))

def transmittance(g):
    r = g.node("LightPath", "Ray Length")
    return g.vec(*[g.m("EXPONENT", g.m("MULTIPLY", r, -k)) for k in SIGMA])

def veil(g, shader, tr):
    """Add in-scattered light over any surface shader already tinted by tr."""
    d = g.v("SCALE", g.node("NewGeometry", "Incoming"), scale=-1.)
    e = g.node("Emission", Color=g.v("MULTIPLY", fog(g, d), g.v("SUBTRACT", (1, 1, 1), tr)))
    g.L.new(g.v("ADD", e.node.inputs["Color"].links[0].from_socket, beams(g, d, g.node("LightPath", "Ray Length"))), e.node.inputs["Color"])
    a = g.N.new("ShaderNodeAddShader"); g.L.new(shader, a.inputs[0]); g.L.new(e, a.inputs[1])
    g.L.new(a.outputs[0], next(n for n in g.N if n.type == "OUTPUT_MATERIAL").inputs[0])

def caustics(g):
    q = along_sun(g, drift(g, g.node("NewGeometry", "Position")), .55)
    q = g.v("ADD", q, g.v("SCALE", g.node("TexNoise", "Color", Vector=q, Scale=.9, Detail=2.), scale=.8))
    c = None
    for sc_, w in ((1.5, 15.), (2.7, 11.)):
        e = g.node("TexVoronoi", "Distance", feature="DISTANCE_TO_EDGE", Vector=q, Scale=sc_)
        k = g.m("EXPONENT", g.m("MULTIPLY", e, -w)); c = k if c is None else g.m("ADD", c, g.m("MULTIPLY", k, .7))
    up = g.m("MULTIPLY", g.v("DOT_PRODUCT", g.node("NewGeometry", "Normal"), tuple(SUN)), 1.6, True)
    return g.m("ADD", .70, g.m("MULTIPLY", g.m("MULTIPLY", g.m("POWER", c, 1.5), 4.2), up))

def wet(mat):
    """Put a surface material under water: caustic light, absorption, veil."""
    g = G(mat.node_tree); b = g.N["Principled BSDF"]; tr = transmittance(g)
    col = b.inputs["Base Color"].links[0].from_socket
    g.L.new(g.v("MULTIPLY", g.v("SCALE", col, scale=caustics(g)), tr), b.inputs["Base Color"])
    g.L.new(tr, b.inputs["Specular Tint"]); veil(g, b.outputs[0], tr); return mat

# --- water surface at z = 0: true refraction, so Snell's window and total reflection come for free
me = bpy.data.meshes.new("surface"); R = 600
me.from_pydata([(-R, -R, 0), (R, -R, 0), (R, R, 0), (-R, R, 0)], [], [(0, 1, 2, 3)])
sea = bpy.data.objects.new("surface", me); sc.collection.objects.link(sea)
sea.visible_shadow = sea.visible_diffuse = False
m = bpy.data.materials.new("sea"); me.materials.append(m); g = G(m.node_tree); g.N.remove(g.N["Principled BSDF"])
p = g.xyz(drift(g, g.node("NewGeometry", "Position"))); T = clock(g); hgt = None
for sc_, amp, sp in ((.10, 1.5, .25), (.38, .42, .5), (1.5, .085, 1.), (5., .014, 1.8)):
    q = g.vec(g.m("ADD", p[0], g.m("MULTIPLY", T, sp)), g.m("MULTIPLY", p[1], .7), g.m("MULTIPLY", T, sp*.7))
    n = g.m("MULTIPLY", g.node("TexNoise", 0, Vector=q, Scale=sc_, Detail=3.), amp); hgt = n if hgt is None else g.m("ADD", hgt, n)
tr = transmittance(g)
nrm = g.node("Bump", Height=hgt, Strength=1., Distance=1.)
veil(g, g.node("BsdfGlass", Color=tr, IOR=1.333, Roughness=0., Normal=nrm), tr)

# --- world: open water to the eye, bright sky only through the surface
w = bpy.data.worlds.new("w"); sc.world = w; g = G(w.node_tree); d = g.node("TexCoord", "Generated")
disc = g.m("POWER", g.m("MAXIMUM", g.v("DOT_PRODUCT", d, tuple(AIR)), 0.), 260.)
sky = g.v("ADD", (.75, 1.05, 1.25), g.v("SCALE", (26., 23., 17.), scale=disc))
mx = g.N.new("ShaderNodeMix"); mx.data_type = "RGBA"
g.L.new(g.node("LightPath", "Is Transmission Ray"), mx.inputs[0]); g.L.new(g.v("ADD", fog(g, d), beams(g, d, FAR)), mx.inputs[6]); g.L.new(sky, mx.inputs[7])
g.L.new(mx.outputs[2], g.N["Background"].inputs[0])
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN")); sc.collection.objects.link(sun)
sun.rotation_euler = SUN.to_track_quat("Z", "Y").to_euler(); sun.data.energy, sun.data.angle = 5.5, .03; sun.data.color = (.80, 1, .95)

# --- whales
def swim(ob, t, rate, phase, flap, bend=1.):
    """Travelling body wave plus pectoral sweep, applied straight to the mesh."""
    me = ob.data; n = len(me.vertices)
    if "rest" not in KEEP.setdefault(ob.name, {}):
        c = np.empty(n*3, "f4"); me.vertices.foreach_get("co", c); k = np.empty(n, "i4"); me.attributes["part"].data.foreach_get("value", k)
        KEEP[ob.name] = dict(rest=c.reshape(-1, 3), part=k)
    c, k = KEEP[ob.name]["rest"].copy(), KEEP[ob.name]["part"]; ph = 2*np.pi*rate*t+phase
    for i, sd in ((1, 1), (3, -1)):
        q = k == i; root = np.array([sd*.075, -.265, -.055]); v = c[q]-root; u = np.abs(v[:, 0])/.31
        up = flap[0]+flap[1]*np.sin(ph*.5+(.5 if sd > 0 else 0))+.22*u*np.sin(ph*.5-.9); tw = flap[2]+.18*np.sin(ph*.5+1.2)*u
        y, z = v[:, 1]*np.cos(tw)-v[:, 2]*np.sin(tw), v[:, 1]*np.sin(tw)+v[:, 2]*np.cos(tw)
        x, z = v[:, 0]*np.cos(up)-sd*z*np.sin(up), sd*v[:, 0]*np.sin(up)+z*np.cos(up)
        yaw = -sd*flap[3]; c[q] = np.stack([x*np.cos(yaw)+y*np.sin(yaw), -x*np.sin(yaw)+y*np.cos(yaw), z], -1)+root
    s = np.clip(-c[:, 1], 0, 1.1); c[:, 2] += bend*(.004+.075*np.clip(s-.3, 0, 1)**1.7)*np.sin(ph-s*4.2)
    me.vertices.foreach_set("co", c.astype("f4").ravel()); me.update()
KEEP = {}; mat = wet(whale.skin())
me_ = whale.build("me"); me_.data.materials.append(mat); me_.scale = (13,)*3
calf = bpy.data.objects.new("calf", me_.data.copy()); sc.collection.objects.link(calf); calf.scale = (6.4,)*3
barn = whale.barnacles(me_); barn[0].data.materials.append(wet(whale.plain("shell", (.012, .014, .014), (.42, .41, .36), .85)))

# --- a school of small silver fish that opens around the whale
NF = 1500; rng = np.random.default_rng(11)
u, a_ = np.meshgrid(np.linspace(0, 1, 9), np.linspace(0, 2*np.pi, 8, endpoint=False), indexing="ij"); rad = np.sin(np.pi*np.clip(u*.93+.03, 0, 1))**.8
body_ = np.stack([.045*rad*np.cos(a_), .5-u, .105*rad*np.sin(a_)], -1).reshape(-1, 3)
FT = np.concatenate([body_, [(0, -.42, 0), (0, -.66, .13), (0, -.56, 0), (0, -.66, -.13)]]); nb = len(FT)
ff = [tuple(q) for q in whale.grid_faces(9, 8, True)]; tail = [(nb-4, nb-3, nb-2), (nb-4, nb-2, nb-1)]
fm = bpy.data.meshes.new("fish"); fm.from_pydata(np.zeros((NF*nb, 3)), [], [tuple(int(v)+i*nb for v in q) for i in range(NF) for q in ff+tail]); fm.shade_smooth()
fm.attributes.new("white", "FLOAT", "POINT").data.foreach_set("value", np.tile(np.clip(.75-FT[:, 2]*9, 0, 1), NF).astype("f4"))
fish = bpy.data.objects.new("fish", fm); sc.collection.objects.link(fish); fm.materials.append(wet(whale.plain("silver", (.03, .06, .07), (.55, .62, .62), .3, .55, .4)))
F0, FP, FL = rng.normal(0, 1, (NF, 3))*(5.2, 6.5, 1.7), rng.uniform(0, 6.28, NF), rng.uniform(.20, .30, NF)
def school(t):
    o = np.array([-3.5+.75*t, 30-2.35*t, .6+.5*np.sin(t*.4)]); w = .28*t+F0[:, 1]*.10
    p = F0.copy(); p[:, 0] += 1.6*np.sin(w+F0[:, 2]); p[:, 2] += .9*np.sin(w*1.3+F0[:, 0]*.35)+.12*np.sin(t*2+FP); p += o
    c = np.array([1.6, 0, .2]); v = (p-c)[:, [0, 2]]; r = np.linalg.norm(v, axis=1)+1e-6     # keep clear of the whale and the eye
    near = np.exp(-(np.maximum(p[:, 1]-3, 0)/6)**2); r2 = np.sqrt(r**2+(3.6*near)**2); p[:, [0, 2]] = c[[0, 2]]+v*(r2/r)[:, None]; return p
# --- marine snow, stretched along its travel like a real shutter would
NP = 5200; box = np.array([16., 20., 10.]); P0 = rng.uniform(0, 1, (NP, 3))*box; PS = rng.lognormal(-6.15, .45, NP)
OC = np.array([(1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1), (0, 1, 0), (0, -1, 0)], float)
pm = bpy.data.meshes.new("snow"); tri = [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)]
pm.from_pydata(np.zeros((NP*6, 3)), [], [tuple(v+i*6 for v in q) for i in range(NP) for q in tri]); snow = bpy.data.objects.new("snow", pm); sc.collection.objects.link(snow)
snow.visible_shadow = snow.visible_diffuse = snow.visible_glossy = snow.visible_transmission = False
sm_ = bpy.data.materials.new("snow"); pm.materials.append(sm_); g = G(sm_.node_tree); g.N.remove(g.N["Principled BSDF"]); tr = transmittance(g)
veil(g, g.node("Emission", Color=g.v("MULTIPLY", tr, (.16, .30, .32))), tr)

cam = bpy.data.objects.new("eye", bpy.data.cameras.new("eye")); sc.collection.objects.link(cam); sc.camera = cam
cam.data.lens, cam.data.clip_start, cam.data.clip_end = 17, .05, 3000

def pose(t):
    e = np.clip(t/20, 0, 1); depth = -12.5+8.7*e*e*(3-2*e)                     # rise from the blue toward the light
    for c in CLOCKS: c.default_value = t+40
    me_.location = (0, 0, depth); swim(me_, t, .16, 0., (.02, .26, -.12, .50), .6); whale.stick(*barn, me_)
    calf.location = (5.7+.5*np.sin(t*.35), 3.9+.6*np.sin(t*.22), depth+1.75+.45*np.sin(t*.5)); calf.rotation_euler = (.12+.07*np.sin(t*.5), .16*np.sin(t*.31), -.62+.10*np.sin(t*.27))
    swim(calf, t, .30, 1.1, (-.25, .38, -.1, .30), 1.25)
    pos = Vector((2.45, -5.5, depth+.78+.05*np.sin(t))); aim = Vector((3.7+.4*np.sin(t*.3), 8, depth+.85+4.6*e**3+.25*np.sin(t*.5)))
    q = (aim-pos).to_track_quat("-Z", "Y").to_euler(); q.rotate_axis("Z", .035*np.sin(t*.42)); cam.location, cam.rotation_euler = pos, q
    for n in EYES:
        for i in range(3): n.inputs[i].default_value = pos[i]
    p = school(t); d = (school(t+.05)-p)/.05+(0, SPEED, 0); d[:, 2] *= .6; d /= np.linalg.norm(d, axis=1)[:, None]
    x = np.cross(d, (0, 0, 1)); x /= np.linalg.norm(x, axis=1)[:, None]; z = np.cross(x, d); L_ = np.repeat(FT[None], NF, 0)*FL[:, None, None]
    L_[..., 0] += FL[:, None]*.10*np.clip(.3-FT[None, :, 1], 0, 1)*np.sin(t*16+FP[:, None]+FT[None, :, 1]*5)
    co = p[:, None]+L_[..., :1]*x[:, None]+L_[..., 1:2]*d[:, None]+L_[..., 2:]*z[:, None]; co[..., 2] += depth
    fm.vertices.foreach_set("co", co.astype("f4").ravel()); fm.update()
    q = (P0+np.array([.05, -SPEED, -.03])*t+.12*np.sin(P0[:, [1, 2, 0]]*3+t*.5)) % box-box*(.5, .15, .5)+np.array(pos)
    far = np.linalg.norm(q-np.array(pos), axis=1); s_ = PS*np.clip((far-.5)/.8, 0, 1)
    co = q[:, None]+OC[None]*s_[:, None, None]*np.array([1, 1, 1])+OC[None]*np.array([0, 1, 0])*(SPEED/96)*(s_ > 0)[:, None, None]
    pm.vertices.foreach_set("co", co.astype("f4").ravel()); pm.update()

def setup(w, h, spp, threads=0):
    r = sc.render; r.engine = "CYCLES"; r.resolution_x, r.resolution_y = w, h
    if threads: r.threads_mode, r.threads = "FIXED", threads
    r.image_settings.file_format, r.image_settings.color_mode, r.image_settings.color_depth = "PNG", "RGB", "16"
    c = sc.cycles; c.samples = spp; c.use_adaptive_sampling = False; c.use_denoising = True; c.denoiser = "OPENIMAGEDENOISE"
    c.max_bounces, c.transmission_bounces, c.glossy_bounces, c.sample_clamp_direct, c.sample_clamp_indirect = 3, 2, 1, 12, 4
    sc.view_settings.look = "AgX - Medium High Contrast"; sc.view_settings.exposure = .45

def frame(t, path):
    pose(t); sc.render.filepath = str(path); bpy.ops.render.render(write_still=True)
