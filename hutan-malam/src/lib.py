"""Pustaka aset prosedural (numpy -> Blender mesh) untuk 'Hutan Malam'."""
import bpy, math, numpy as np, addon_utils
from numpy import pi
from mathutils import Vector
addon_utils.enable("cycles")
TAU = 2*math.pi

# ---------- noise ----------
def _hash(ix, iy, iz, s):
    h = (ix*374761393 + iy*668265263 + iz*2147483647 + s*1274126177) & 0xffffffff
    h = ((h ^ (h >> 13))*1274126177) & 0xffffffff
    return ((h ^ (h >> 16)) & 0xffff)/65535.0
def noise(p, s=0):
    p = np.asarray(p, float); i = np.floor(p).astype(np.int64); f = p-i; f = f*f*(3-2*f)
    r = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                w = (f[..., 0] if dx else 1-f[..., 0])*(f[..., 1] if dy else 1-f[..., 1])*(f[..., 2] if dz else 1-f[..., 2])
                r = r+w*_hash(i[..., 0]+dx, i[..., 1]+dy, i[..., 2]+dz, s)
    return r*2-1
def fbm(p, o=4, s=0, g=.5):
    p = np.asarray(p, float); a = 1; r = 0; n = 0
    for k in range(o):
        r = r+a*noise(p*2**k, s+k*17); n += a; a *= g
    return r/n
def sstep(a, b, x):
    x = np.clip((x-a)/(b-a), 0, 1); return x*x*(3-2*x)

# ---------- mesh builder ----------
class Build:
    def __init__(s): s.v=[]; s.f=[]; s.c=[]; s.l=[]; s.n=0
    def add(s, V, F, C=(1,1,1), L=None):
        V = np.asarray(V, float).reshape(-1,3); F = np.asarray(F)
        C = np.broadcast_to(np.asarray(C, float), V.shape)
        L = np.zeros_like(V) if L is None else np.broadcast_to(np.asarray(L,float), V.shape)
        if F.shape[1]==3: F = np.c_[F, F[:,2]]      # segi tiga disimpan sbg quad merosot
        s.v.append(V); s.f.append(F+s.n); s.c.append(C); s.l.append(L); s.n += len(V)
    def scatter(s, V, F, pos, R, scale, col, L=None, colmul=None):
        """salin mesh (V,F) ke banyak titik; R (n,3,3)"""
        n=len(pos); m=len(V); scale=np.asarray(scale,float).reshape(n,1,-1)
        P=np.einsum('nij,nmj->nmi', R, np.broadcast_to(V,(n,m,3))*scale)+np.asarray(pos)[:,None,:]
        C=np.broadcast_to(np.asarray(col,float).reshape(n,1,3),(n,m,3))
        if colmul is not None: C=C*colmul.reshape(1,m,-1)
        if L is not None:
            LL=np.broadcast_to(L,(n,m,3)).copy(); LL[:,:,2]=np.random.rand(n,1)
            LL=LL.reshape(-1,3)
        else: LL=None
        FF=(np.broadcast_to(F,(n,)+F.shape)+np.arange(n)[:,None,None]*m).reshape(-1,F.shape[1])
        s.add(P.reshape(-1,3),FF,C.reshape(-1,3),LL)
    def obj(s, name, mat, smooth=True):
        return mesh(name, np.concatenate(s.v), np.concatenate(s.f), mat, np.concatenate(s.c), np.concatenate(s.l), smooth)

def mesh(name, V, F, mat=None, C=None, L=None, smooth=True):
    me=bpy.data.meshes.new(name); F=np.asarray(F,np.int32); V=np.asarray(V,np.float32)
    if F.shape[1]==4:
        tri=F[:,2]==F[:,3]
        sizes=np.where(tri,3,4); mask=np.ones(F.shape,bool); mask[tri,3]=False; idx=F[mask]
    else: sizes=np.full(len(F),3); idx=F.ravel()
    me.vertices.add(len(V)); me.vertices.foreach_set('co',V.ravel())
    me.loops.add(len(idx)); me.loops.foreach_set('vertex_index',idx.astype(np.int32))
    me.polygons.add(len(F)); st=np.r_[0,np.cumsum(sizes)[:-1]].astype(np.int32)
    me.polygons.foreach_set('loop_start',st)
    me.polygons.foreach_set('use_smooth',np.full(len(F),smooth))
    for nm,A in (('Col',C),('luv',L)):
        if A is not None:
            at=me.attributes.new(nm,'FLOAT_VECTOR','POINT'); at.data.foreach_set('vector',np.asarray(A,np.float32).ravel())
    me.update(calc_edges=True)
    ob=bpy.data.objects.new(name,me); bpy.context.collection.objects.link(ob)
    if mat: me.materials.append(mat)
    return ob
def setverts(ob, V):
    ob.data.vertices.foreach_set('co',np.asarray(V,np.float32).ravel()); ob.data.update()

def grid(nu,nv,wrap=False):
    a=np.arange(nu-1)[:,None]; m=nv if wrap else nv-1; b=np.arange(m)[None,:]; b2=(b+1)%nv
    return np.stack([a*nv+b,a*nv+b2,(a+1)*nv+b2,(a+1)*nv+b],-1).reshape(-1,4)

# ---------- putaran ----------
def rotz(a): a=np.asarray(a,float); c,s=np.cos(a),np.sin(a); o,z=np.ones_like(a),np.zeros_like(a); return np.stack([np.stack([c,-s,z],-1),np.stack([s,c,z],-1),np.stack([z,z,o],-1)],-2)
def rotx(a): a=np.asarray(a,float); c,s=np.cos(a),np.sin(a); o,z=np.ones_like(a),np.zeros_like(a); return np.stack([np.stack([o,z,z],-1),np.stack([z,c,-s],-1),np.stack([z,s,c],-1)],-2)
def roty(a): a=np.asarray(a,float); c,s=np.cos(a),np.sin(a); o,z=np.ones_like(a),np.zeros_like(a); return np.stack([np.stack([c,z,s],-1),np.stack([z,o,z],-1),np.stack([-s,z,c],-1)],-2)

# ---------- bentuk ----------
def leaf(nu=9,nv=5,width=.35,droop=.3,fold=.15,tip=.12,wave=.0,seed=0,heart=0):
    """daun sepanjang +Y, 1 unit, hujung menitis (drip tip)"""
    u=np.linspace(0,1,nu)[:,None]; v=np.linspace(-1,1,nv)[None,:]
    w=width*np.sin(np.pi*np.clip(u,0,1)**(.75))**.8*(1-tip)+.0
    w=w*np.where(u>.8,1-(u-.8)/.2*.55,1); w=np.maximum(w,.006)
    if heart: w=width*np.clip(np.sqrt(np.clip(1-((u-.28)/.72)**2,0,1)),0,1)**1.3; w=np.maximum(w,.004)
    x=w*v; y=u*np.ones_like(v)
    if heart: y=y-heart*np.abs(v)**1.5*(1-u)**3
    z=-droop*u**2+fold*np.abs(x)*1.2
    if wave: z=z+wave*noise(np.stack([x*6,y*6,0*x+seed],-1),seed)
    V=np.stack([x*1.,y,z],-1).reshape(-1,3)
    L=np.stack([u*np.ones_like(v),v*np.ones_like(u),0*x],-1).reshape(-1,3)
    return V,grid(nu,nv),L
def tube(P,r,n=8,wob=0,seed=0):
    P=np.asarray(P,float); r=np.broadcast_to(r,(len(P),)); T=np.gradient(P,axis=0); T/=np.linalg.norm(T,axis=1,keepdims=True)+1e-9
    up=np.array([[1,0,0]]) if np.abs(T[:,2]).mean()>.6 else np.array([[0,0,1.]]); A=np.cross(T,up); A/=np.linalg.norm(A,axis=1,keepdims=True); B=np.cross(T,A)
    a=np.arange(n)/n*TAU
    V=P[:,None]+r[:,None,None]*(np.cos(a)[None,:,None]*A[:,None]+np.sin(a)[None,:,None]*B[:,None])
    if wob: V=V+(V-P[:,None])*wob*fbm(V*3/max(r.max(),1e-3)*.2,3,seed)[...,None]
    return V.reshape(-1,3),grid(len(P),n,True)
def revolve(r,z,n=32):
    a=np.arange(n)/n*TAU; r=np.asarray(r)[:,None]; z=np.asarray(z)[:,None]
    V=np.stack([r*np.cos(a),r*np.sin(a),z*np.ones(n)],-1); return V.reshape(-1,3),grid(len(r),n,True)

def fern(b,pos,n=9,size=1.,seed=0,col=(.05,.16,.04),npin=22,upright=1.0):
    """paku-pakis: pelepah melengkung dgn anak daun"""
    g=np.random.default_rng(seed); LV,LF,LL=leaf(4,3,.16,.15,.1)
    for k in range(n):
        az=k/n*TAU+g.normal()*.25; s=size*g.uniform(.7,1.1); t=np.linspace(0,1,npin)
        h=upright*s*(1.05*t-.75*t**2.2); d=s*(.25*t+.75*t**1.6)*g.uniform(.8,1.1)
        P=np.stack([d*np.cos(az),d*np.sin(az),h],-1)+pos
        V,F=tube(P,.007*size*(1.1-t),4); b.add(V,F,np.array(col)*.5,[0.5,0.5,0])
        T=np.gradient(P,axis=0); T/=np.linalg.norm(T,axis=1,keepdims=True)
        side=np.cross(T,[0,0,1]); side/=np.linalg.norm(side,axis=1,keepdims=True)+1e-9; nn=np.cross(side,T)
        ln=s*.30*np.sin(np.pi*np.clip(t*.93+.07,0,1))**.8*(1-t*.35)
        for sg in (1,-1):
            y=side*sg*.93+T*.32; y/=np.linalg.norm(y,axis=1,keepdims=True); x=np.cross(y,nn); z=np.cross(x,y)
            R=np.stack([x,y,z],-1); c=np.array(col)*g.uniform(.6,1.4,(npin,1))
            b.scatter(LV,LF,P[2:],R[2:],ln[2:,None]*[[1,1,1]],c[2:],LL)

def licuala(b,pos,n=7,size=1.,seed=0,col=(.05,.15,.04)):
    """palas (Licuala): daun kipas berlipat"""
    g=np.random.default_rng(seed)
    for k in range(n):
        az=k/n*TAU+g.normal()*.3; s=size*g.uniform(.75,1.15); lean=g.uniform(.35,.95); h=s*g.uniform(.7,1.3)
        t=np.linspace(0,1,8); P=np.stack([np.cos(az)*lean*s*t**1.4,np.sin(az)*lean*s*t**1.4,h*t],-1)+pos
        V,F=tube(P,.012*s,5); b.add(V,F,np.array(col)*.5,[.5,.5,0])
        na=72; ang=np.linspace(-2.6,2.6,na); rr=np.array([0,.25,.5,.75,1.])[:,None]
        teeth=1-.10*(np.abs((ang*9/np.pi)%1-.5)*2)
        rad=.55*s*rr*np.where(rr==1,teeth,1)
        x=rad*np.sin(ang); y=rad*np.cos(ang); z=.022*s*rr*np.where(np.arange(na)%2,1,-1)-.12*s*rr**2
        VV=np.stack([x,y,z*np.ones_like(x)],-1).reshape(-1,3)
        R=rotz(az-np.pi/2)@rotx(-g.uniform(.3,.9)); VV=VV@R.T+P[-1]
        L=np.stack([rr*np.ones(na),0.5+0*x,0*x+g.random()],-1).reshape(-1,3)
        b.add(VV,grid(5,na),np.array(col)*g.uniform(.6,1.3),L)

def tree(b,pos,r=.4,H=14,nb=6,flare=1.6,bh=2.2,seed=0,lean=0,nz=90,na=120):
    """balak dgn akar banir"""
    g=np.random.default_rng(seed); z=(np.linspace(0,1,nz)**1.9)*H; a=np.arange(na)/na*TAU
    Z,A=np.meshgrid(z-.3,a,indexing='ij'); R=np.ones_like(Z)*r*(1-.25*Z/H)
    for k in range(nb):
        a0=k/nb*TAU+g.normal()*.18; hh=bh*g.uniform(.6,1.25); ff=flare*g.uniform(.7,1.2)
        d=(A-a0-.15*np.sin(Z*2+k)+np.pi)%TAU-np.pi
        f=np.clip(1-Z/hh,0,1)**1.9
        R=R+r*ff*f*np.exp(-(d/(.10+.10*(1-f)))**2)*1.6
    P=np.stack([R*np.cos(A),R*np.sin(A),Z],-1)
    n=fbm(P*[3/r*.35,3/r*.35,.8/r*.35],4,seed); n2=fbm(P*[14,14,3],3,seed+5)
    R=R*(1+.10*n)+.02*n2
    P=np.stack([R*np.cos(A)+lean*Z*.1+.1*np.sin(Z*.5+seed),R*np.sin(A)+.1*np.cos(Z*.4+seed),Z],-1)+pos
    c=.5+.5*n2[...,None]*np.ones(3); b.add(P.reshape(-1,3),grid(nz,na,True),c.reshape(-1,3))
def vine(b,p0,p1,sag=1.,r=.02,seed=0,n=60):
    g=np.random.default_rng(seed); t=np.linspace(0,1,n)[:,None]; P=np.array(p0)*(1-t)+np.array(p1)*t
    P[:,2]-=sag*4*(t*(1-t))[:,0]; P+=.08*np.stack([noise(np.c_[t*9,0*t+i,0*t+seed],seed+i) for i in range(3)],-1)
    V,F=tube(P,r*(1+.3*np.sin(t[:,0]*40)),8); b.add(V,F,.5)
def moss(b,P,N,size=.02,seed=0,col=(.06,.13,.02),per=1,thin=.18):
    """helai lumut halus pada titik P dgn normal N"""
    g=np.random.default_rng(seed); P=np.repeat(P,per,0); N=np.repeat(N,per,0); n=len(P)
    d=N+g.normal(size=(n,3))*.55; d/=np.linalg.norm(d,axis=1,keepdims=True); s=size*g.uniform(.4,1.3,(n,1))
    w=np.cross(d,g.normal(size=(n,3))); w/=np.linalg.norm(w,axis=1,keepdims=True); q=P+g.normal(size=(n,3))*size*.35
    mid=q+d*s*.55+g.normal(size=(n,3))*s*.1; top=q+d*s+np.array([0,0,-.25])*s+g.normal(size=(n,3))*s*.15
    V=np.stack([q-w*s*thin*.5,q+w*s*thin*.5,mid+w*s*thin*.6,mid-w*s*thin*.6,top],1)
    c=np.array(col)*g.uniform(.5,1.6,(n,1))*(1+.4*g.normal(size=(n,1))*[1,0,0]); c=np.clip(c,0.003,1)
    C=c[:,None,:]*np.array([.25,.25,1,1,1.7])[None,:,None]
    i=np.arange(n)[:,None]*5; F=np.concatenate([i+[0,1,2,3],i+[3,2,4,4]])
    b.add(V.reshape(-1,3),F,C.reshape(-1,3),[.3,.5,0])

def mushroom(capb,gillb,pos,h=.1,r=.05,bell=.5,bend=(0,0),seed=0,tilt=(0,0),hue=1.,n=40,gills=30):
    """Mycena: topi berbentuk loceng + insang radial + batang lut cahaya. luv.x = faktor cahaya"""
    g=np.random.default_rng(seed); pos=np.asarray(pos,float)
    t=np.linspace(0,1,12); bx=bend[0]*h*t**2; by=bend[1]*h*t**2
    P=np.stack([bx,by,h*t],-1)+pos+np.stack([0*t,0*t,0*t],-1); P[:,:2]+=.03*h*np.stack([np.sin(t*5+seed),np.cos(t*4+seed)],-1)
    V,F=tube(P,r*(.13-.05*t+.05*np.exp(-t*9)),10); capb.add(V,F,hue,np.stack([.25+.5*np.repeat(t,10)**2,0*V[:,0],0*V[:,0]+1],-1))
    R=rotx(tilt[0]-bend[1]*.9)@roty(tilt[1]+bend[0]*.9)
    s=np.linspace(0,1,16); hh=r*(.35+.9*bell)
    rr=r*np.sin(s*np.pi/2)**(.9); zz=hh*(np.cos(s*np.pi/2)**(1.15))
    rr=np.r_[rr,r*.985,r*.93]; zz=np.r_[zz,-.035*r,-.02*r]; ss=np.r_[s,1,1]; ss=ss.copy()
    V,F=revolve(np.maximum(rr,1e-5),zz,n); a=np.tile(np.arange(n)/n*TAU,len(rr)); S=np.repeat(ss,n)
    V=V*(1+ .012*np.cos(a*gills)[:,None]*(S**2)[:,None]); V[:,2]+=r*.07*S**3*(np.sin(a*3+seed)+.5*np.sin(a*5+2*seed))
    V=V@R.T+P[-1]; capb.add(V,F,hue,np.stack([.16+.84*S**2.6,S,a/TAU*gills],-1))
    # insang
    ga=np.arange(gills)/gills*TAU; u=np.linspace(.12,.95,6)
    top=hh*np.cos(np.arcsin(np.clip(u**1.1,0,1)))**1.15*.92; bot=top-r*.30*np.sin(np.pi*u**.8)**.7; bot=np.maximum(bot,-.03*r)
    X=np.stack([np.c_[u*r,top],np.c_[u*r,bot]],1)    # (6,2,2)
    V=np.stack([X[None,...,0]*np.cos(ga)[:,None,None],X[None,...,0]*np.sin(ga)[:,None,None],np.broadcast_to(X[None,...,1],(gills,6,2))],-1)
    F0=grid(6,2); F=(F0[None]+np.arange(gills)[:,None,None]*12).reshape(-1,4)
    gillb.add(V.reshape(-1,3)@R.T+P[-1],F,hue,[1,.5,0])
    return P[-1]

# ---------- bahan ----------
def nt(name):
    m=bpy.data.materials.new(name); m.use_nodes=True; t=m.node_tree; t.nodes.clear(); return m,t
class N:
    def __init__(s,t): s.t=t
    def __call__(s,typ,inp={},**kw):
        n=s.t.nodes.new('ShaderNode'+typ)
        for k,v in kw.items(): setattr(n,k,v)
        for k,v in inp.items():
            i=n.inputs[k]
            if hasattr(v,'bl_idname') and hasattr(v,'outputs'): v=v.outputs[0]
            if isinstance(v,bpy.types.NodeSocket): s.t.links.new(v,i)
            else: i.default_value=v
        return n
    def math(s,op,a,b=0.,c=None,clamp=False):
        d={0:a,1:b}
        if c is not None: d[2]=c
        return s('Math',d,operation=op,use_clamp=clamp)
    def mix(s,f,a,b,bt='MIX'):
        n=s.t.nodes.new('ShaderNodeMix'); n.data_type='RGBA'; n.blend_type=bt
        for sock,v in ((n.inputs[0],f),(n.inputs[6],a),(n.inputs[7],b)):
            if hasattr(v,'outputs'): v=v.outputs[0]
            if isinstance(v,bpy.types.NodeSocket): s.t.links.new(v,sock)
            else: sock.default_value=(*v,1) if isinstance(v,(tuple,list)) and len(v)==3 else v
        return n.outputs[2]
    def attr(s,nm): return s('Attribute',attribute_name=nm)
    def ramp(s,f,*stops):
        r=s('ValToRGB',{0:f}); e=r.color_ramp.elements
        while len(e)<len(stops): e.new(.5)
        for el,(p,c) in zip(e,stops): el.position=p; el.color=(*c,1) if not np.isscalar(c) else (c,c,c,1)
        return r.outputs[0]
    def out(s,sh,disp=None):
        o=s('OutputMaterial',{0:sh}); return o

def mat_foliage(name='daun',transl=.35,rough=.32,veins=1.,spec=.5,bump=.15,vs=14.):
    m,t=nt(name); n=N(t); col=n.attr('Col').outputs['Vector']; sp=n('SeparateXYZ',{0:n.attr('luv').outputs['Vector']})
    av=n.math('ABSOLUTE',sp.outputs[1]); ph=n.math('SUBTRACT',n.math('MULTIPLY',sp.outputs[0],vs),n.math('MULTIPLY',av,vs*.32))
    w=n.math('ABSOLUTE',n.math('SUBTRACT',n.math('FRACT',ph),.5)); side=n.math('SUBTRACT',1.,n.math('MULTIPLY',w,11.),clamp=True)
    mid=n.math('SUBTRACT',1.,n.math('MULTIPLY',av,16.),clamp=True); vein=n.math('MULTIPLY',n.math('MAXIMUM',mid,n.math('MULTIPLY',side,.55)),veins)
    nz=n('TexNoise',{'Scale':9.,'Detail':3.}); k=n.ramp(nz.outputs[0],(.3,.45),(.7,1.35))
    c=n.mix(1.,col,k,'MULTIPLY'); c=n.mix(n.math('MULTIPLY',vein,.45),c,(.16,.24,.08))
    bp=n('Bump',{'Strength':bump,'Distance':.01,'Height':n.math('ADD',n.math('MULTIPLY',vein,-.8),n.math('MULTIPLY',nz.outputs[0],.5))})
    p=n('BsdfPrincipled',{'Base Color':c,'Roughness':rough,'Specular IOR Level':spec,'Normal':bp})
    tr=n('BsdfTranslucent',{'Color':n.mix(1.,c,(1.3,1.6,.7),'MULTIPLY')})
    n.out(n('MixShader',{0:transl,1:p,2:tr})); return m
def mat_bark(name='kulit',moss=.5,scale=3.,dark=1.):
    m,t=nt(name); n=N(t); co=n('NewGeometry'); pos=co.outputs['Position']
    mp=n('Mapping',{0:pos,'Scale':(1,1,.25)})
    a=n('TexNoise',{'Vector':mp,'Scale':scale*3,'Detail':8.,'Roughness':.65}); v=n('TexVoronoi',{'Vector':mp,'Scale':scale*5},feature='DISTANCE_TO_EDGE')
    c=n.ramp(a.outputs[0],(.3,(.012*dark,.009*dark,.007*dark)),(.55,(.05*dark,.038*dark,.028*dark)),(.75,(.13*dark,.11*dark,.085*dark)))
    mn=n('TexNoise',{'Vector':pos,'Scale':scale*.8,'Detail':6.}); nz=n('SeparateXYZ',{0:co.outputs['Normal']})
    mf=n.ramp(n.math('ADD',mn.outputs[0],n.math('MULTIPLY',nz.outputs[2],.22)),(.62-.25*moss,0.),(.74-.25*moss,1.))
    fine=n('TexNoise',{'Vector':pos,'Scale':scale*40,'Detail':3.})
    mc=n.ramp(fine.outputs[0],(.3,(.008,.02,.004)),(.7,(.07,.13,.02)))
    c=n.mix(mf,c,mc); h=n.math('ADD',n.math('ADD',a.outputs[0],n.math('MULTIPLY',v.outputs[0],1.2)),n.math('MULTIPLY',n.math('MULTIPLY',mf,fine.outputs[0]),1.5))
    bp=n('Bump',{'Strength':.9,'Distance':.06/scale*1.5,'Height':h}); r=n.ramp(a.outputs[0],(.3,.35),(.7,.75))
    n.out(n('BsdfPrincipled',{'Base Color':c,'Roughness':r,'Normal':bp})); return m
def mat_ground(scale=1.,wet=.5):
    m,t=nt('tanah'); n=N(t); pos=n('NewGeometry').outputs['Position']
    a=n('TexNoise',{'Vector':pos,'Scale':6*scale,'Detail':10.,'Roughness':.7}); b=n('TexNoise',{'Vector':pos,'Scale':.9*scale,'Detail':4.})
    c=n.ramp(a.outputs[0],(.3,(.006,.004,.003)),(.6,(.035,.022,.013)),(.8,(.07,.05,.03)))
    mc=n.ramp(a.outputs[0],(.35,(.006,.016,.003)),(.7,(.05,.10,.018)))
    c=n.mix(n.ramp(b.outputs[0],(.48,0.),(.58,1.)),c,mc)
    r=n.ramp(b.outputs[0],(.40,.12),(.47,.75)) if wet else .8
    bp=n('Bump',{'Strength':.8,'Distance':.04/scale,'Height':a.outputs[0]})
    n.out(n('BsdfPrincipled',{'Base Color':c,'Roughness':r,'Normal':bp})); return m
def mat_glow(name,col=(.25,1.,.45),e=1.,base=(.5,.6,.5),gill=False):
    """badan cendawan bercahaya; Value 'power' boleh dianimasi"""
    m,t=nt(name); n=N(t); sp=n('SeparateXYZ',{0:n.attr('luv').outputs['Vector']}); hue=n('SeparateXYZ',{0:n.attr('Col').outputs['Vector']})
    lw=n('LayerWeight',{0:.35}); nz=n('TexNoise',{'Scale':60.,'Detail':3.})
    pw=n('Value'); pw.name='power'; pw.outputs[0].default_value=e
    f=n.math('MULTIPLY',n.math('POWER',sp.outputs[0],1.6),n.math('ADD',.65,n.math('MULTIPLY',nz.outputs[0],.6)))
    if not gill:
        st=n.math('ADD',.35,n.math('MULTIPLY',n.math('ABSOLUTE',n.math('SUBTRACT',n.math('FRACT',sp.outputs[2]),.5)),1.9))
        f=n.math('MULTIPLY',n.math('MULTIPLY',f,st),n.math('ADD',.45,n.math('MULTIPLY',lw.outputs[1],1.3)))
    bk=n('NewGeometry').outputs['Backfacing']; f=n.math('MULTIPLY',n.math('MULTIPLY',f,pw),hue.outputs[0])
    if not gill: f=n.math('MULTIPLY',f,n.math('SUBTRACT',1.,n.math('MULTIPLY',bk,.85)))
    bc=(*base,1) if gill else n.mix(bk,base,(.03,.10,.06))
    c2=n.mix(n.math('MULTIPLY',f,.16,clamp=True),col,(.6,1.,.7))
    em=n('Emission',{0:c2,1:f})
    p=n('BsdfPrincipled',{'Base Color':bc,'Roughness':.28,'Specular IOR Level':.6,'Subsurface Weight':0.})
    tr=n('BsdfTranslucent',{0:bc}); mx=n('MixShader',{0:.45,1:p,2:tr})
    n.out(n('AddShader',{0:mx,1:em})); m.cycles.emission_sampling='NONE'; return m
def mat_water(name='air',ior=1.33,rough=0.):
    m,t=nt(name); n=N(t); n.out(n('BsdfGlass',{0:(1,1,1,1),'Roughness':rough,'IOR':ior})); return m

# ---------- pemandangan ----------
def reset(w=1280,h=720,spp=24):
    for c in (bpy.data.objects,bpy.data.meshes,bpy.data.materials,bpy.data.lights,bpy.data.cameras):
        for o in list(c): c.remove(o)
    s=bpy.context.scene; s.render.engine='CYCLES'; s.render.resolution_x=w; s.render.resolution_y=h; s.render.resolution_percentage=100
    c=s.cycles; c.samples=spp; c.use_adaptive_sampling=False; c.adaptive_threshold=.05; c.use_denoising=True; c.denoiser='OPENIMAGEDENOISE'
    c.denoising_input_passes='RGB_ALBEDO_NORMAL'; c.max_bounces=3; c.diffuse_bounces=1; c.glossy_bounces=2; c.transmission_bounces=6; c.transparent_max_bounces=6
    c.caustics_reflective=False; c.caustics_refractive=False; c.sample_clamp_indirect=3; c.sample_clamp_direct=20; c.use_light_tree=True
    c.seed=3; c.use_animated_seed=True
    s.render.use_persistent_data=True; s.view_layers[0].use_pass_z=True
    im=s.render.image_settings
    try: im.media_type='MULTI_LAYER_IMAGE'
    except Exception: pass
    im.file_format='OPEN_EXR_MULTILAYER'; im.color_depth='16'; im.exr_codec='ZIP'
    return s
def world(top=(.012,.03,.05),hor=(.03,.07,.09),low=(.002,.004,.004),k=1.):
    w=bpy.data.worlds.new('w'); bpy.context.scene.world=w; w.use_nodes=True; t=w.node_tree; t.nodes.clear(); n=N(t)
    z=n('SeparateXYZ',{0:n('TexCoord').outputs['Generated']}).outputs[2]
    c=n.ramp(n.math('ADD',n.math('MULTIPLY',z,.5),.5),(.42,low),(.52,hor),(.85,top))
    o=n('OutputWorld',{0:n('Background',{0:c,1:k})}); return w
def camera(lens=35,f=None,sens=36):
    cd=bpy.data.cameras.new('cam'); o=bpy.data.objects.new('cam',cd); bpy.context.collection.objects.link(o); bpy.context.scene.camera=o
    cd.lens=lens; cd.clip_start=.001; cd.clip_end=500
    if f: cd.dof.use_dof=True; cd.dof.aperture_fstop=f
    return o
def aim(cam,eye,at,roll=0,focus=None):
    eye,at=Vector(eye),Vector(at); q=(at-eye).to_track_quat('-Z','Y'); cam.rotation_mode='QUATERNION'
    from mathutils import Quaternion
    cam.location=eye; cam.rotation_quaternion=q@Quaternion((0,0,1),roll)
    if focus is not None: cam.data.dof.focus_distance=focus
def light(kind,loc,energy,col,size=.1,to=None,angle=None,blend=.5):
    l=bpy.data.lights.new(kind,kind); o=bpy.data.objects.new(kind,l); bpy.context.collection.objects.link(o)
    o.location=loc; l.energy=energy; l.color=col
    if kind=='AREA': l.size=size
    elif kind=='SUN': l.angle=size
    else: l.shadow_soft_size=size
    if kind=='SPOT': l.spot_size=angle or 1.; l.spot_blend=blend
    if to is not None: o.rotation_mode='QUATERNION'; o.rotation_quaternion=(Vector(to)-Vector(loc)).to_track_quat('-Z','Y')
    return o
def ease(x): x=min(max(x,0),1); return x*x*(3-2*x)
