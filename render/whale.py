"""Procedural humpback. Forward is +Y, up is +Z, unit length (scale to metres)."""
import bpy, numpy as np
from scipy.interpolate import PchipInterpolator as P

S_ = [0, .012, .04, .08, .15, .25, .35, .45, .55, .65, .75, .85, .92, .97, 1]
W = P(S_, [.001, .020, .040, .058, .078, .098, .108, .105, .092, .072, .050, .029, .017, .011, .004])
T = P(S_, [.001, .009, .016, .024, .040, .064, .082, .087, .082, .070, .054, .037, .026, .016, .004])
B = P(S_, [.001, .016, .036, .058, .084, .108, .114, .104, .086, .067, .050, .035, .024, .015, .004])
sm = lambda a, b, x: (lambda t: t*t*(3-2*t))(np.clip((x-a)/(b-a), 0, 1))

def grid_faces(nu, nv, close_v):
    i, j = np.meshgrid(np.arange(nu-1), np.arange(nv if close_v else nv-1), indexing="ij")
    k = (j+1) % nv
    return np.stack([i*nv+j, i*nv+k, (i+1)*nv+k, (i+1)*nv+j], -1).reshape(-1, 4)

def body(ns=700, na=480, seed=3):
    rng = np.random.default_rng(seed)
    s = np.linspace(0, 1, ns)**1.15
    a = np.linspace(0, 2*np.pi, na, endpoint=False)          # 0 = side, pi/2 = back
    s, a = np.meshgrid(s, a, indexing="ij")
    c, n = np.cos(a), np.sin(a)
    x = W(s)*np.sign(c)*np.abs(c)**.92
    z = np.where(n > 0, T(s), B(s))*np.sign(n)*np.abs(n)**.95
    # ventral pleats, chin to navel, fading out toward the flanks
    pleat = sm(.10, .45, -n)*sm(.015, .06, s)*(1-sm(.50, .60, s))
    d = -.0032*pleat*(1-np.abs(np.sin(a*26)))**2.2
    # mouth line sweeping down to the eye
    mouth = -.12 - .55*sm(.12, .21, s)
    d -= .0035*np.exp(-((n-mouth)/.045)**2)*(1-sm(.19, .22, s))*sm(.005, .03, s)
    # tubercles: one median row and two lateral rows on the rostrum, more along the jaw
    for row, count, lo, hi in ((np.pi/2, 9, .02, .15), (1.0, 11, .02, .17), (np.pi-1.0, 11, .02, .17),
                               (-.45, 10, .02, .15), (np.pi+.45, 10, .02, .15)):
        for s0 in np.linspace(lo, hi, count):
            s1, a1 = s0+rng.normal(0, .0025), row+rng.normal(0, .06)
            r = rng.uniform(.0024, .0036)
            da = np.angle(np.exp(1j*(a-a1)))*np.maximum(W(s), .01)
            d += rng.uniform(.0022, .0034)*np.exp(-((s-s1)**2+da**2)/r**2)
    # low dorsal hump and knuckles down the tail stock
    ridge = np.exp(-((a-np.pi/2)/.16)**2)
    d += ridge*(.020*np.exp(-((s-.655)/.022)**2)*(1+.6*np.tanh((s-.655)/.012))
                + .0022*sm(.70, .74, s)*(1-sm(.92, .95, s))*(1+np.sin(s*330)))
    k = 1+d/np.maximum(np.hypot(x, z), .006)
    co = np.stack([x*k, -s, z*k], -1).reshape(-1, 3)
    white = sm(.15, .75, -n)*(1-sm(.55, .8, s))
    return co, grid_faces(ns, na, True), white.ravel()

def blade(root, span, chord, thick, sweep, droop, tub=0, serr=0, notch=0, nu=260, nv=96, side=1):
    """Lofted hydrofoil: used for the pectoral fins and the flukes."""
    u = np.linspace(0, 1, nu)[:, None]; v = np.linspace(0, 2*np.pi, nv, endpoint=False)[None]
    c = chord(u); q = (1-np.cos(v))/2                          # 0 = leading edge, 1 = trailing
    lead = np.exp(-(q/.16)**2); trail = np.exp(-((1-q)/.12)**2)
    y = -(q-.3)*c + tub*lead*np.abs(np.sin(u*np.pi*9.5))**1.5*(1-u*.5)*(u > .06)
    y += serr*trail*np.sin(u*95)*np.sin(u*41+1) - sweep(u) + notch*trail*np.exp(-(u/.07)**2)
    h = thick*c*np.sqrt(np.clip(q, 0, 1))*(1-q)*2.6*np.sign(np.sin(v))
    x = side*(u*span)*np.ones_like(v); z = h + droop(u)
    co = np.stack([x, y, z], -1).reshape(-1, 3) + np.array(root)
    return co, grid_faces(nu, nv, True), np.broadcast_to(sm(-.2, .5, -np.sin(v)), (nu, nv)).ravel()*(.95 if tub else .62)

def build(name="whale"):
    parts = [body()]
    pec = P([0, .1, .3, .6, .85, .96, 1], [.050, .062, .066, .056, .038, .020, .003])
    flk = P([0, .15, .4, .7, .92, 1], [.085, .088, .070, .042, .016, .002])
    for sd in (1, -1):
        parts.append(blade((sd*.075, -.265, -.055), .31, pec, .13, lambda u: .02*u+.075*u**2,
                           lambda u: -.05*u+.012*u**2, tub=.0065, serr=.0012, side=sd))
        parts.append(blade((sd*.001, -.965, 0), .165, flk, .085, lambda u: .070*u**1.35,
                           lambda u: .006*u**2, serr=.0022, notch=.022, side=sd))
    V, F, C, off, part = [], [], [], 0, []
    for i, (co, f, w) in enumerate(parts):
        V.append(co); F.append(f+off); C.append(w); part.append(np.full(len(co), i)); off += len(co)
    V, F, C, part = map(np.concatenate, (V, F, C, part))
    me = bpy.data.meshes.new(name); me.from_pydata(V, [], F.tolist()); me.shade_smooth()
    me.attributes.new("white", "FLOAT", "POINT").data.foreach_set("value", C.astype("f4"))
    me.attributes.new("part", "INT", "POINT").data.foreach_set("value", part.astype("i4"))
    ob = bpy.data.objects.new(name, me); bpy.context.scene.collection.objects.link(ob)
    return ob

def skin():
    m = bpy.data.materials.new("skin"); nt = m.node_tree; N, L = nt.nodes, nt.links
    b = N["Principled BSDF"]; tc = N.new("ShaderNodeTexCoord")
    def noise(scale, detail=8, rough=.6):
        n = N.new("ShaderNodeTexNoise"); L.new(tc.outputs["Object"], n.inputs["Vector"])
        n.inputs["Scale"].default_value, n.inputs["Detail"].default_value, n.inputs["Roughness"].default_value = scale, detail, rough
        return n.outputs[0]
    def math(op, x, y):
        n = N.new("ShaderNodeMath"); n.operation = op
        for i, v in enumerate((x, y)):
            if isinstance(v, (int, float)): n.inputs[i].default_value = v
            else: L.new(v, n.inputs[i])
        return n.outputs[0]
    def ramp(f, stops):
        n = N.new("ShaderNodeValToRGB"); L.new(f, n.inputs[0]); e = n.color_ramp.elements
        while len(e) < len(stops): e.new(.5)
        for k, (p, c) in zip(e, stops): k.position, k.color = p, (*c, 1)
        return n.outputs[0]
    at = N.new("ShaderNodeAttribute"); at.attribute_name = "white"
    # pigment border broken up by noise, so white areas blotch instead of fading
    mask = ramp(math("ADD", at.outputs["Fac"], math("MULTIPLY", math("SUBTRACT", noise(14), .5), 1.5)),
                [(.44, (0, 0, 0)), (.60, (1, 1, 1))])
    dark = ramp(noise(38), [(.3, (.006, .008, .011)), (.7, (.030, .036, .042))])
    pale = ramp(noise(60), [(.3, (.20, .22, .22)), (.7, (.46, .48, .46))])
    def mixc(f, x, y):
        n = N.new("ShaderNodeMix"); n.data_type = "RGBA"
        for i, v in ((0, f), (6, x), (7, y)):
            if isinstance(v, tuple): n.inputs[i].default_value = (*v, 1)
            else: L.new(v, n.inputs[i])
        return n.outputs[2]
    # rake marks and scratches: long thin streaks in two crossing directions, grouped in patches
    def streaks(rot, scale, seed):
        r = N.new("ShaderNodeVectorRotate"); r.rotation_type = "EULER_XYZ"; r.inputs["Rotation"].default_value = rot; L.new(tc.outputs["Object"], r.inputs["Vector"])
        mp = N.new("ShaderNodeMapping"); mp.inputs["Scale"].default_value = scale; mp.inputs["Location"].default_value = (seed,)*3; L.new(r.outputs[0], mp.inputs[0])
        n = N.new("ShaderNodeTexNoise"); L.new(mp.outputs[0], n.inputs["Vector"]); n.inputs["Scale"].default_value, n.inputs["Detail"].default_value = 1., 1.5
        return ramp(n.outputs[0], [(.67, (0, 0, 0)), (.73, (1, 1, 1))])
    line = math("MULTIPLY", math("MAXIMUM", streaks((.25, 0, .35), (420, 11, 420), 3.), streaks((-.5, .2, -.3), (520, 15, 520), 8.)),
                ramp(noise(8, 3), [(.46, (0, 0, 0)), (.64, (.42, .42, .42))]))
    # round barnacle scars
    vo = N.new("ShaderNodeTexVoronoi"); L.new(tc.outputs["Object"], vo.inputs["Vector"]); vo.inputs["Scale"].default_value = 85
    spot = math("MULTIPLY", ramp(vo.outputs["Distance"], [(.10, (1, 1, 1)), (.17, (0, 0, 0))]), ramp(noise(11, 2), [(.54, (0, 0, 0)), (.66, (.45, .45, .45))]))
    col = mixc(spot, mixc(line, mixc(mask, dark, pale), (.26, .28, .28)), (.34, .35, .33))
    # centimetre-scale mottling and pores, the detail that only 4K resolves
    fine = math("MULTIPLY", ramp(noise(210, 7, .72), [(.32, (.42, .42, .42)), (.68, (1, 1, 1))]), ramp(noise(1500, 3, .7), [(.36, (.55, .55, .55)), (.56, (1, 1, 1))]))
    sc_ = N.new("ShaderNodeVectorMath"); sc_.operation = "SCALE"; L.new(col, sc_.inputs[0]); L.new(math("MULTIPLY", fine, 1.45), sc_.inputs["Scale"])
    L.new(sc_.outputs[0], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value = .38; b.inputs["Specular IOR Level"].default_value = .16
    bp = N.new("ShaderNodeBump"); bp.inputs["Strength"].default_value = .8; bp.inputs["Distance"].default_value = .004
    L.new(math("ADD", noise(90), math("ADD", math("MULTIPLY", noise(420, 6, .7), .45), math("MULTIPLY", noise(1500, 3), .14))), bp.inputs["Height"])
    L.new(bp.outputs[0], b.inputs["Normal"])
    return m

def barnacles(ob, count=260, seed=5):
    """Clusters on the chin, brow and fin edges. Returns (object, anchor vertex ids, template)."""
    rng = np.random.default_rng(seed); me = ob.data; n = len(me.vertices)
    c = np.empty(n*3, "f4"); me.vertices.foreach_get("co", c); c = c.reshape(-1, 3)
    p = np.empty(n, "i4"); me.attributes["part"].data.foreach_get("value", p)
    head = np.flatnonzero((p == 0) & (c[:, 1] > -.24) & (c[:, 1] < -.02)); fin = np.flatnonzero(((p == 1) | (p == 3)) & (np.abs(c[:, 0]) > .12))
    fin = fin[np.argsort(-(c[fin, 1]+np.abs(c[fin, 0])*.25))[:len(fin)//7]]
    ids = []
    for pool, k in ((head, 22), (fin, 16)):
        for ctr in rng.choice(pool, k):
            near = pool[np.argsort(((c[pool]-c[ctr])**2).sum(1))[:900]]; ids.append(rng.choice(near, count//38+1))
    ids = np.concatenate(ids); a = np.linspace(0, 2*np.pi, 32, endpoint=False)
    prof = np.array([(1.12, -.15), (1., .10), (.84, .42), (.62, .68), (.47, .76), (.37, .70), (.26, .40), (.05, .22)]); K = len(prof)
    rib = 1+.13*np.cos(a*8)*np.abs(np.cos(a*4))+.03*np.sin(a*3+1)
    tpl = np.stack([np.outer(prof[:, 0], np.cos(a)*rib), np.outer(prof[:, 0], np.sin(a)*rib), np.repeat(prof[:, 1:], 32, 1)], -1).reshape(-1, 3)
    size = rng.uniform(.0011, .0028, len(ids)); f = grid_faces(K, 32, True)
    m2 = bpy.data.meshes.new("barnacles"); m2.from_pydata(np.zeros((len(ids)*len(tpl), 3)), [], np.concatenate([f+i*len(tpl) for i in range(len(ids))]).tolist()); m2.shade_smooth()
    tone = np.repeat([.35, .6, .85, 1., .9, .35, .04, .0], 32)*np.tile(.72+.28*np.cos(a*8), K)
    m2.attributes.new("white", "FLOAT", "POINT").data.foreach_set("value", (tone[None]*rng.uniform(.55, 1., (len(ids), 1))).astype("f4").ravel())
    o2 = bpy.data.objects.new("barnacles", m2); bpy.context.scene.collection.objects.link(o2); o2.scale = ob.scale
    return o2, ids, tpl[None]*size[:, None, None]

def stick(o2, ids, tpl, ob):
    """Seat barnacles on the current (deformed) skin."""
    me = ob.data; n = len(me.vertices); c = np.empty(n*3, "f4"); me.vertices.foreach_get("co", c); q = np.empty(n*3, "f4"); me.vertex_normals.foreach_get("vector", q)
    c, z = c.reshape(-1, 3)[ids], q.reshape(-1, 3)[ids]; x = np.cross(z, (.31, .9, .2)); x /= np.linalg.norm(x, axis=1)[:, None]; y = np.cross(z, x)
    o2.data.vertices.foreach_set("co", (c[:, None]+tpl[..., :1]*x[:, None]+tpl[..., 1:2]*y[:, None]+tpl[..., 2:]*z[:, None]).astype("f4").ravel())
    o2.location = ob.location; o2.data.update()

def plain(name, dark, pale, rough=.6, metal=0., spec=.2):
    m = bpy.data.materials.new(name); N, L = m.node_tree.nodes, m.node_tree.links; b = N["Principled BSDF"]
    at = N.new("ShaderNodeAttribute"); at.attribute_name = "white"; r = N.new("ShaderNodeValToRGB"); L.new(at.outputs["Fac"], r.inputs[0])
    for k, c in zip(r.color_ramp.elements, (dark, pale)): k.color = (*c, 1)
    L.new(r.outputs[0], b.inputs["Base Color"])
    b.inputs["Roughness"].default_value, b.inputs["Metallic"].default_value, b.inputs["Specular IOR Level"].default_value = rough, metal, spec
    return m
