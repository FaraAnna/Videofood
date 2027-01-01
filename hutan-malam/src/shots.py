"""Enam shot. Setiap shot: build() -> update(t 0..1) ; juga pulangkan titik kelip-kelip utk pasca."""
from lib import *
from lib import _hash

LITTER=[(.10,.045,.018),(.06,.03,.014),(.13,.07,.025),(.035,.022,.013),(.05,.06,.02)]
def litter(b,g,n,x,y,zf,s=(.06,.16),lift=.01):
    px=g.uniform(*x,n); py=g.uniform(*y,n); pz=zf(px,py)+lift*g.random(n)
    col=np.array(LITTER)[g.integers(0,5,n)]*g.uniform(.5,1.5,(n,1)); var=g.integers(0,4,n)
    for k in range(4):
        V,F,L=leaf(7,5,[.28,.22,.34,.2][k],[-.25,.3,-.1,.15][k],[.6,-.5,.9,.3][k],wave=.10,seed=k); i=var==k; m=i.sum()
        R=rotz(g.uniform(0,TAU,m))@rotx(g.normal(0,.35,m))@roty(g.normal(0,.35,m))
        b.scatter(V,F,np.stack([px,py,pz],-1)[i],R,g.uniform(*s,(m,1))*[[1,1,1]],col[i],L)
def log(b,p0,p1,r,seed=0,nu=160,nv=96):
    """kayu tumbang; pulangkan titik+normal utk lumut"""
    t=np.linspace(0,1,nu)[:,None]; P=np.array(p0)*(1-t)+np.array(p1)*t; P[:,2]+=.06*r*np.sin(t[:,0]*7)
    V,F=tube(P,r,nv); V=V.reshape(nu,nv,3); d=V-P[:,None]; d/=np.linalg.norm(d,axis=-1,keepdims=True)
    k=fbm(V*[1/r*.8]*3,5,seed)*.22+fbm(V*[5/r]*3,3,seed+3)*.05; V=V+d*(k*r)[...,None]
    b.add(V.reshape(-1,3),F,.5); return V.reshape(-1,3),d.reshape(-1,3)
def fsurf(V,N_,g,n,up=.1):
    w=np.clip(N_[:,2]-up,0,1)*(.3+np.clip(fbm(V*9,3,9)+.35,0,1)); i=g.choice(len(V),n,p=w/w.sum()); return V[i]+g.normal(size=(n,3))*.004,N_[i]

# ============ 1 & 6: lantai hutan ============
def forest():
    g=np.random.default_rng(11); np.random.seed(1)
    zf=lambda x,y: .35*fbm(np.stack([x*.25,y*.25,0*x],-1),4,2)+.06*fbm(np.stack([x*1.6,y*1.6,0*x],-1),3,5)+.05*np.abs(x)**1.35*.55
    nx,ny=320,420; X,Y=np.meshgrid(np.linspace(-14,14,nx),np.linspace(-4,34,ny)); Z=zf(X,Y)
    mesh('tanah',np.stack([X,Y,Z],-1).reshape(-1,3),grid(ny,nx),mat_ground(1.))
    b=Build(); litter(b,g,15000,(-6,6),(-2.5,14),zf,(.10,.26)); b.obj('serasah',mat_foliage('serasah',.1,.50,.6,.35))
    bt=Build()
    T=[(-3.0,6.2,.55,2.3,3.4),(3.7,8.4,.75,2.3,4.2),(-6.5,11,.6,1.8,3),(1.2,16,.7,2,3.6),(-2.6,18,.45,1.6,2.4),(7.5,14,.6,1.8,3),(-9,18,.8,2,4),(5,22,.7,2,3),(-5.5,25,.7,2,3),(10,24,.8,2,3),(.3,28,.6,2,3),(-12,26,.8,2,3)]
    for i,(x,y,r,fl,bh) in enumerate(T): tree(bt,(x,y,float(zf(np.array(x),np.array(y)))),r,16,5+i%3,fl,bh,i*7+1)
    for i in range(26):
        x=g.uniform(-11,11); y=g.uniform(9,31)
        if abs(x)<1.2: x+=2.4
        tree(bt,(x,y,float(zf(np.array(x),np.array(y)))),g.uniform(.07,.2),15,4,.5,.6,i+90,g.normal(),40,24)
    for i in range(16):
        x=g.uniform(-6,6); y=g.uniform(5,16); vine(bt,(x,y,11),(x+g.uniform(-3,3),y+g.uniform(-2,2),g.choice([0,9])),g.uniform(.5,4),g.uniform(.015,.05),i)
    bt.obj('pokok',mat_bark('kulit',.55,2.2))
    bl=Build(); LV,LN=log(bl,(-2.6,2.7,.16),(1.9,4.3,.30),.25,4); LV2,LN2=log(bl,(1.3,1.5,.02),(3.6,2.6,.22),.13,8,100,60); bl.obj('balak',mat_bark('balak',.9,5))
    bm=Build()
    P,Nn=fsurf(LV,LN,g,42000,-.1); moss(bm,P,Nn,.035,1); P,Nn=fsurf(LV2,LN2,g,16000,-.1); moss(bm,P,Nn,.03,2)
    px,py=g.uniform(-3.5,3.5,90000),g.uniform(-1,8,90000); k=fbm(np.stack([px*.9,py*.9,0*px],-1),3,31)>.12; px,py=px[k],py[k]
    moss(bm,np.stack([px,py,zf(px,py)],-1),np.tile([0,0,1.],(len(px),1)),.05,3); bm.obj('lumut',mat_foliage('lumut',.4,.6,0.))
    bf=Build(); spots=[(-1.9,1.2,.75),(2.2,3.5,.8),(-3.6,3.4,1.1),(-1.1,5.6,.9),(1.5,6.3,1.),(3.3,5.1,1.2),(-4.7,6.8,1.3),(.2,8.5,1.),(-1.9,9.6,1.2),(2.3,11,1.3),(5.3,7,1.4),(-.9,13,1.3),(4.5,12,1.4),(-4.8,13,1.5),(1.9,.55,.5),(-2.9,-.1,.8)]
    for i,(x,y,s) in enumerate(spots): fern(bf,np.array([x,y,float(zf(np.array(x),np.array(y)))-.03]),9+i%4,s,i)
    for i,(x,y,s) in enumerate([(-4.3,4.9,1.5),(4.6,6.4,1.7),(-2.2,12.,1.7),(3.3,14.5,1.9),(-6.4,8.7,2),(6.8,10,2),(0.6,19,2)]): licuala(bf,np.array([x,y,float(zf(np.array(x),np.array(y)))]),8,s,i)
    # keladi di latar depan
    V,F,L=leaf(14,9,.42,.35,.25,wave=.03,heart=.28)
    for (x,y,s,nn) in [(-2.55,.55,.62,7),(2.75,1.15,.6,7),(-3.9,2.1,.8,6),(3.9,3.3,.9,7)]:
        z0=float(zf(np.array(x),np.array(y)))
        for k in range(nn):
            az=k/nn*TAU+g.normal()*.3; h=s*g.uniform(.7,1.3); d=s*.45; tt=np.linspace(0,1,8); P=np.stack([x+d*np.cos(az)*tt**1.5,y+d*np.sin(az)*tt**1.5,z0+h*tt],-1)
            VV,FF=tube(P,.012*s,6); bf.add(VV,FF,(.03,.06,.02),[.5,.5,0]); R=rotz(az-np.pi/2)@rotx(-g.uniform(.5,1.))
            bf.scatter(V,F,P[-1:],R[None],[[s*.75]*3],[np.array([.035,.12,.035])*g.uniform(.7,1.3)],L)
    bf.obj('tumbuhan',mat_foliage('daun',.35,.3))
    # cendawan
    cb,gb=Build(),Build(); C=[]
    def cluster(c,n,s,seed,sp=.14,zfun=None):
        gg=np.random.default_rng(seed)
        for k in range(n):
            x=c[0]+gg.normal()*sp; y=c[1]+gg.normal()*sp*.7
            if zfun is None: z=float(zf(np.array(x),np.array(y)))
            else:
                V_=zfun; d=(V_[:,0]-x)**2+(V_[:,1]-y)**2; i=np.where(d<d.min()+.0008)[0]; z=V_[i,2].max()
            ss=s*gg.uniform(.5,1.25); mushroom(cb,gb,(x,y,z-.01),ss*gg.uniform(1.3,2.1),ss*gg.uniform(.55,.8),gg.uniform(.3,.8),gg.normal(size=2)*.25,seed*40+k,gg.normal(size=2)*.15,gg.uniform(.6,1.2),22,16)
        C.append((c[0],c[1],(z if zfun is None else z)+.12,n*s))
    for i,(x,y,n,s) in enumerate([(-1.7,3.0,10,.11),(-.9,3.25,13,.125),(.1,3.65,11,.115),(.9,3.95,10,.11)]): cluster((x,y),n,s,i+1,.15,LV)
    cluster((2.1,1.9),8,.06,9,.1,LV2); cluster((2.8,2.2),7,.055,10,.1,LV2)
    for i,(x,y,n,s) in enumerate([(-.75,1.35,7,.07),(1.05,2.35,8,.08),(-2.7,4.9,12,.11),(2.5,7.,14,.12),(-.3,7.2,10,.11),(-3.6,8.6,12,.13),(1.3,10.5,12,.13),(3.6,11,12,.13),(-1.5,15,14,.15),(4.5,17,12,.15),(-4.2,14,12,.14)]): cluster((x,y),n,s,i+20,.2)
    m1=mat_glow('topi',(.02,1.,.38),.95,(.40,.46,.38)); m2=mat_glow('insang',(.02,1.,.38),1.5,(.4,.5,.4),True); cb.obj('topi',m1); gb.obj('insang',m2)
    Ls=[light('POINT',(x,y,z+.06),e*5.0,(.16,1.,.5),.10) for x,y,z,e in C]
    world((.010,.028,.045),(.03,.075,.10),(.003,.006,.007),.9)
    light('SPOT',(-7,24,17),12500,(.45,.72,1.),.6,(0,5,0),.75,.8); light('SPOT',(8,12,14),1700,(.4,.7,1.),.5,(-.5,3,0),.55,.9); light('AREA',(-2,-3,5),55,(.35,.65,.9),4,(0,4,0))
    return zf,m1,m2,Ls
def shot1():
    zf,m1,m2,Ls=forest(); cam=camera(26,2.8); base=[l.data.energy for l in Ls]
    def up(t,T):
        e=t; aim(cam,(-.55+.6*e,-1.0+1.15*e,.74-.08*e),(-.05+.1*e,5.2,.62+.06*e),0,4.0-.9*e)
        for i,(l,b) in enumerate(zip(Ls,base)): l.data.energy=b*(.35+.65*ease(t*2.2-i*.05))*(.92+.08*math.sin(T*2+i))
        k=.35+.65*ease(t*2); m1.node_tree.nodes['power'].outputs[0].default_value=.95*k; m2.node_tree.nodes['power'].outputs[0].default_value=1.5*k
    return cam,up
def shot6():
    zf,m1,m2,Ls=forest(); cam=camera(26,2.8); base=[l.data.energy for l in Ls]
    def up(t,T):
        e=ease(t); aim(cam,(.35-.9*e,.75-1.75*e,.55+.19*e),(0-.05*e,5.2,.66-.04*e),0,2.6+1.4*e)
        for i,(l,b) in enumerate(zip(Ls,base)): l.data.energy=b*(1.15+.1*math.sin(T*2+i))
    return cam,up

# ============ 2: makro cendawan ============
def shot2():
    g=np.random.default_rng(5); np.random.seed(2); S=10.   # 1 unit = 10 cm
    bl=Build(); V,Nn=log(bl,(-9,.3,-1.35),(9,-.2,-1.25),1.35,21,420,200); V2,N2=log(bl,(-9,7,-2.2),(9,9,-.8),1.3,33,160,90); bl.obj('balak',mat_bark('balak',1.,1.6))
    bm=Build(); sel=(np.abs(V[:,0])<4.5); w=np.clip(Nn[:,2]+.15,0,1)*sel*(.15+np.clip(fbm(V*1.1,3,9)+.25,0,1)); i=g.choice(len(V),150000,p=w/w.sum())
    moss(bm,V[i]+g.normal(size=(len(i),3))*.03*[1,1,0],Nn[i],.17,1,(.05,.12,.018),1,.13)
    # sporofit lumut
    j=g.choice(len(V),420,p=w/w.sum())
    for q in V[j]:
        h=g.uniform(.22,.5); t=np.linspace(0,1,7); P=q+np.stack([.12*h*np.sin(t*2+q[0]*9),.12*h*np.cos(t*2+q[0]*5),h*t],-1); VV,FF=tube(P,np.r_[np.full(5,.004),.014,.006],5); bm.add(VV,FF,(.14,.07,.02),[.5,.5,0])
    bm.obj('lumut',mat_foliage('lumut',.45,.5,0.))
    cb,gb=Build(),Build(); top=[]
    def surf(x,y): d=(V[:,0]-x)**2+(V[:,1]-y)**2; k=d<.006; return V[k,2].max() if k.any() else V[np.argmin(d),2]
    M=[(0.,-.35,1.55,.62,.75,(.10,-.05)),(-.72,-.15,1.05,.46,.6,(-.25,-.1)),(.62,-.1,1.95,.55,.7,(.22,.05)),(.45,-.75,.72,.34,.85,(.2,-.25)),(-.38,-.85,.55,.26,.95,(-.2,-.2)),(1.15,-.45,.95,.38,.7,(.35,-.1)),(-1.3,.1,.75,.33,.8,(-.3,0)),(-.15,.45,2.1,.5,.65,(-.1,.1)),(1.75,.1,1.2,.42,.6,(.2,0)),(-2.0,-.2,.6,.28,.9,(-.1,-.1)),(-1.85,.5,1.35,.45,.6,(-.15,.1)),(2.4,-.35,.55,.25,.9,(.1,-.1)),(-2.7,.3,1.,.4,.7,(0,0)),(2.9,.3,1.4,.45,.6,(.1,0))]
    for k,(x,y,h,r,be,bd) in enumerate(M): mushroom(cb,gb,(x,y,surf(x,y)-.08),h,r,be,bd,k+3,(-.10,.04),1. if k%3 else 1.15,120,40); top.append((x+bd[0]*h,y+bd[1]*h,surf(x,y)+h))
    for k in range(26):   # kelompok latar belakang
        x,y=g.uniform(-7,7),g.uniform(6.5,9.5); mushroom(cb,gb,(x,y,-.9+.15*x*.5+g.uniform(0,.3)),g.uniform(.8,2),g.uniform(.3,.6),.7,g.normal(size=2)*.2,k+50,(0,0),1.5,30,16)
    m1=mat_glow('topi',(.02,1.,.38),.42,(.36,.40,.33)); m2=mat_glow('insang',(.02,1.,.38),.95,(.45,.5,.42),True); cb.obj('topi',m1); gb.obj('insang',m2)
    # titisan embun di topi & lumut
    dw=Build(); sv,sf=revolve(np.maximum(np.sin(np.linspace(0,np.pi,9)),1e-4),np.cos(np.linspace(0,np.pi,9)),12); k=g.choice(len(V),420,p=w/w.sum()); dp=V[k]+[0,0,.11]+g.normal(size=(420,3))*.03
    dw.scatter(sv,sf,dp,np.tile(np.eye(3),(420,1,1)),g.uniform(.008,.034,(420,1))*[[1,1,1]],np.ones((420,3))); dw.obj('embun',mat_water())
    Ls=[light('POINT',(x,y-.05,z-.25),1.9*(.5+r),(.10,1.,.40),.22) for (x,y,z),(_,_,h,r,*_x) in zip(top[:10],M)]; base=[l.data.energy for l in Ls]
    bf=Build()
    for i,(x,y,s) in enumerate([(-4.5,4,3.2),(4.2,5,3.6),(0,11,5),(-7,10,5),(7,11,5)]): fern(bf,np.array([x,y,-1.3]),10,s,i+4)
    bf.obj('pakis',mat_foliage('daun',.4,.35))
    world((.010,.03,.045),(.018,.05,.06),(.002,.005,.006),.8)
    light('AREA',(-5,6,7),900,(.4,.7,1.),2.2,(0,0,0)); light('AREA',(5,3,4),260,(.45,.75,1.),1.8,(0,0,.6)); light('AREA',(0,-7,4),95,(.5,.8,1.),4,(0,0,.5))
    cam=camera(70,None); cam.data.dof.use_dof=True; cam.data.dof.aperture_fstop=.11
    def up(t,T):
        e=ease(t)*.5+t*.5; a=-.34+.50*e; d=11.6-1.6*e; aim(cam,(d*math.sin(a),-d*math.cos(a),.22+.30*e),(.05,0,1.16),0,d-.40)
        for i,(l,b) in enumerate(zip(Ls,base)): l.data.energy=b*(.78+.30*math.sin(T*1.9-i*.5))
        p=.85+.20*math.sin(T*1.9); m1.node_tree.nodes['power'].outputs[0].default_value=.42*p; m2.node_tree.nodes['power'].outputs[0].default_value=1.5*p
    return cam,up

# ============ 3: titisan air ============
def backdrop(path,seed=3):
    """latar bokeh hutan (dijana numpy) supaya terbias di dalam titisan"""
    g=np.random.default_rng(seed); H,W=900,1600; y,x=np.mgrid[0:H,0:W]; u=x/W; v=y/H
    n=fbm(np.stack([u*5,v*2.2,0*u],-1),4,3); im=np.zeros((H,W,3)); im+=np.stack([.010+.004*n,.040+.020*n,.055+.022*n],-1)*(1.25-v)[...,None]
    im+=np.exp(-(((u-.70)/.20)**2+((v-.16)/.22)**2))[...,None]*[.10,.24,.33]
    for k in range(11):
        c=g.random(); w=g.uniform(.01,.035); im*=(1-.62*np.exp(-((u-c-.02*np.sin(v*4+k))/w)**4))[...,None]
    def disc(cx,cy,r,col,ring=.5):
        d=np.hypot(x-cx*W,y-cy*H)/(r*W); k=sstep(1.06,.94,d)*(1-ring+ring*np.clip(d,0,1)**4); im[:]+=k[...,None]*np.array(col)
    for k in range(64): disc(g.uniform(0,1),np.clip(g.normal(.80,.07),0,1),g.uniform(.010,.030),np.array([.05,.85,.34])*g.uniform(.10,.75))
    for k in range(46): disc(g.uniform(0,1),g.uniform(.08,.72),g.uniform(.005,.015),np.array([.95,.90,.16])*g.uniform(.25,1.3))
    im=np.clip(im,0,4)[::-1]; I=bpy.data.images.new('bokeh',W,H,float_buffer=True); I.pixels.foreach_set(np.concatenate([im,np.ones((H,W,1))],-1).astype(np.float32).ravel()); I.pack(); return I
def drop_profile(V_,n=90):
    """profil titisan tergantung: V_ 0..1 (kecil->hampir jatuh)"""
    s=(1-np.cos(np.linspace(0,np.pi,n)))/2; R=.10+.20*V_; L=R*(1.9+1.1*V_)    # s=0 atas (melekat), 1 bawah
    z=-s*L; th=np.clip((s*L-(L-R*1.0))/R,-1,1); body=R*np.sqrt(np.clip(1-th**2,0,1)); nk=.045+.05*(1-V_)
    up=nk+(R-nk)*sstep(0,1,(s*L)/(L-R))**1.25; r=np.where(s*L>L-R,body,up); r=r*np.sqrt(1-(1-np.clip(s/.26,0,1))**2); r[0]=r[-1]=1e-4; return r,z
def shot3():
    g=np.random.default_rng(8); np.random.seed(3)
    m,t=nt('latar'); n=N(t); im=n('TexImage',{'Vector':n('TexCoord').outputs['UV']}); im.image=backdrop(''); n.out(n('Emission',{0:im.outputs[0],1:1.})); m.cycles.emission_sampling='NONE'
    bpy.ops.mesh.primitive_plane_add(size=1,location=(0,14,2.0),rotation=(np.pi/2,0,0)); bg=bpy.context.object; bg.scale=(21.3,12.,1); bg.data.materials.append(m)
    # daun besar, hujung menitis menghala ke bawah-kanan
    nu,nv=150,61; u=np.linspace(0,1,nu)[:,None]; v=np.linspace(-1,1,nv)[None,:]
    def leafV(k):
        w=1.45*np.sin(np.pi*np.clip(u,0,1)**.8)**.85; w=np.where(u>.60,np.minimum(w,1.45*.93*np.exp(-((u-.60)/.155)**1.35)+.012),w)*np.ones_like(v)
        th=-(.05+ .95*u**2.3+k*u**2); ds=5.2/(nu-1); cx=np.cumsum(np.cos(th)*ds,0); cz=np.cumsum(np.sin(th)*ds,0)
        x=cx*np.ones_like(v); y=w*v; lat=np.abs(v)*w; zz=cz+.16*lat-.10*lat**2+.02*np.sin(u*46-np.abs(v)*9)*lat*(1-u)
        P=np.stack([x,y,zz],-1); return P-P[-1:,nv//2:nv//2+1]
    V0=leafV(0.); L=np.stack([u*np.ones_like(v),v*np.ones_like(u),0*V0[...,0]+.5],-1)
    lf=mesh('daun',V0.reshape(-1,3),grid(nu,nv),mat_foliage('daunbesar',.45,.22,1.,.6,.5,26.),np.broadcast_to([.045,.125,.035],(nu*nv,3)),L.reshape(-1,3))
    bb=Build(); sv,sf=revolve(np.maximum(np.sin(np.linspace(0,np.pi*.5,9)),1e-4),.62*np.cos(np.linspace(0,np.pi*.5,9)),22)
    N_=70; iu=g.integers(int(nu*.52),int(nu*.93),N_); iv=g.integers(6,nv-6,N_); sz=g.uniform(.012,.075,N_)*(1-.4*iu/nu)
    wm=mat_water(); beads=None
    def beadV(Vl):
        p=Vl[iu,iv]; a=Vl[np.minimum(iu+1,nu-1),iv]-p; b=Vl[iu,np.minimum(iv+1,nv-1)]-p; nn=np.cross(a,b); nn/=np.linalg.norm(nn,axis=1,keepdims=True); nn*=np.sign(nn[:,2:3]); a/=np.linalg.norm(a,axis=1,keepdims=True); c=np.cross(nn,a)
        return (np.einsum('nij,mj->nmi',np.stack([a,c,nn],-1),sv)*sz[:,None,None]+p[:,None]).reshape(-1,3)
    bb.add(beadV(V0),(np.broadcast_to(sf,(N_,)+sf.shape)+np.arange(N_)[:,None,None]*len(sv)).reshape(-1,4)); beads=bb.obj('manik',wm)
    r,z=drop_profile(.2); dv,df=revolve(r,z,110); dr=mesh('titis',dv,df,wm); dr2=mesh('titis2',dv,df,wm)
    # daun kedua kabur di latar
    bf=Build(); V,F,LL=leaf(30,9,.3,.5,.2,heart=0)
    for (p,az,tl,s) in [((-5.5,3.5,2.6),-1.9,-.3,4.5),((5.6,5,-1.2),1.1,.5,5),((-4.5,2.5,-2.6),-.9,.7,3.6)]: bf.scatter(V,F,np.array([p]),(rotz(az)@rotx(tl))[None],[[s]*3],[(.03,.10,.03)],LL)
    bf.obj('latar2',mat_foliage('daun',.4,.3))
    bpy.context.scene.cycles.max_bounces=6; world((.02,.06,.08),(.012,.05,.05),(.01,.06,.03),.9)
    light('AREA',(2.5,5,5),620,(.5,.78,1.),1.6,(-1,0,0)); light('AREA',(-4,-3,4),60,(.5,.8,1.),2.5,(-.5,0,0)); light('AREA',(1.5,2.,-4.),90,(.15,1.,.45),2.5,(0,0,0))
    cam=camera(85,None); cam.data.dof.use_dof=True; cam.data.dof.aperture_fstop=.16; fall=.68
    def up(t,T):
        # T saat; lepas pada fall*dur
        tf=t-fall; sag=.10*ease(t/fall) if tf<0 else .10*math.exp(-tf*14)*math.cos(tf*55)
        Vl=leafV(sag); tipz=(leafV(0.)[0,nv//2]-Vl[0,nv//2]); Vl=Vl+tipz; tip=Vl[-1,nv//2]; setverts(lf,Vl.reshape(-1,3)); setverts(beads,beadV(Vl))
        if tf<0:
            vv=.15+.85*(t/fall)**1.3; r,z=drop_profile(vv); wb=1+.015*math.sin(T*9); V,_=revolve(r*wb,z/wb,110); setverts(dr,V+tip+[0,0,.05]); dr2.hide_render=True
            dr['z']=float(tip[2]); dr['x']=float(tip[0])
        else:
            x0,z0=dr.get('x',0.),dr.get('z',0.)-.55; R=.285; tt=tf*4.0; zz=z0-.5*3.4*tt*tt-.28*tt; wb=1+.16*math.exp(-tt*1.2)*math.cos(tt*13)
            a=np.linspace(0,np.pi,90); tail=.34*math.exp(-tt*5); rr=R*np.sin(a)/math.sqrt(wb); zc=R*np.cos(a)*wb+tail*np.clip(np.cos(a),0,1)**6; V,_=revolve(np.maximum(rr,1e-4),zc,110); setverts(dr,V+[x0,0,zz])
            r,z=drop_profile(.02+.16*ease(tf*2.4)); V,_=revolve(r*.8,z*.8,110); setverts(dr2,V+tip+[0,0,.05]); dr2.hide_render=False
        e=ease(t); aim(cam,(.9-.6*e,-8.5+1.2*e,-1.9+.2*e),(-.50+.12*e,0,-.10-.05*e),0,8.9-1.2*e)
    return cam,up

# ============ 4: sungai + kelip-kelip ============
def shot4():
    g=np.random.default_rng(4); np.random.seed(4)
    m,t=nt('sungai'); n=N(t); pos=n('NewGeometry').outputs['Position']; tm=n('Value'); tm.name='time'
    mp=n('Mapping',{0:pos,'Scale':(.55,1.5,1)}); a=n('TexNoise',{'Vector':mp,'W':tm,'Scale':1.6,'Detail':4.},noise_dimensions='4D')
    sx=n('SeparateXYZ',{0:n('VectorMath',{0:pos,1:(-.6,2.6,0)},operation='SUBTRACT')}); rr=n.math('SQRT',n.math('ADD',n.math('MULTIPLY',sx.outputs[0],sx.outputs[0]),n.math('MULTIPLY',sx.outputs[1],sx.outputs[1])))
    rt=n('Value'); rt.name='ring'; ra=n('Value'); ra.name='ringa'
    d=n.math('SUBTRACT',rr,rt); env=n.math('EXPONENT',n.math('MULTIPLY',n.math('MULTIPLY',d,d),-5.)); ring=n.math('MULTIPLY',n.math('MULTIPLY',n.math('SINE',n.math('MULTIPLY',d,17.)),env),ra)
    h=n.math('ADD',n.math('MULTIPLY',a.outputs[0],.55),ring); bp=n('Bump',{'Strength':.28,'Distance':.12,'Height':h})
    n.out(n('BsdfPrincipled',{'Base Color':(.002,.008,.009,1),'Roughness':.03,'IOR':1.33,'Normal':bp})); mw=m
    bpy.ops.mesh.primitive_plane_add(size=160,location=(0,60,0)); bpy.context.object.data.materials.append(m)
    # tebing + pokok berembang
    bt=Build(); bf=Build(); LVv,LF,LL=leaf(4,3,.24,.2,.2); pts=[]; cores=[]
    def berembang(x,y,H,R,seed,nl):
        gg=np.random.default_rng(seed); tree(bt,(x,y,0),.20*H/6,H*.8,6,1.5,H*.16,seed,gg.normal()*.8,50,40)
        ends=[]
        for k in range(20):
            az=gg.uniform(0,TAU); z0=H*gg.uniform(.28,.72); rr_=R*gg.uniform(.45,1.)*(1-.35*max(0,z0/H-.45)); tt=np.linspace(0,1,12); w=.25*R*gg.normal(size=2)
            P=np.stack([x+np.cos(az)*rr_*tt+w[0]*tt**2,y+np.sin(az)*rr_*tt+w[1]*tt**2,z0+H*.26*(tt-.55*tt**2.5)],-1); VV,FF=tube(P,.06*H/6*(1.15-tt),6); bt.add(VV,FF,.5); ends+= [P[5],P[7],P[9],P[11]]
        ends=np.array(ends+[[x+gg.normal()*R*.3,y+gg.normal()*R*.3,H*gg.uniform(.75,1.)] for _ in range(22)])
        c=ends[gg.integers(0,len(ends),nl)]; p=c+gg.normal(size=(nl,3))*R*[.125,.125,.085]; p=p[p[:,2]>.35]; k=len(p)
        R_=rotz(gg.uniform(0,TAU,k))@rotx(gg.normal(-.6,.5,k)); bf.scatter(LVv,LF,p,R_,gg.uniform(.10,.21,(k,1))*H/6*[[1,1,1]],np.array([.035,.085,.035])*gg.uniform(.4,1.5,(k,1)),LL)
        q=p[gg.choice(k,int(nl*.010))]; o=(q-[x,y,H*.5]); o/=np.linalg.norm(o,axis=1,keepdims=True); pts.append(q+o*.22); cores.append((x,y-R*.5,H*.5,H))
        for j in range(60):   # pneumatofor
            a_=gg.uniform(0,TAU); d_=gg.uniform(.3,1)*R*1.1; px,py=x+d_*np.cos(a_),y+d_*np.sin(a_); hh=gg.uniform(.08,.45); VV,FF=tube(np.array([[px,py,-.1],[px,py,hh*.6],[px+.01,py,hh]]),np.array([.035,.022,.004]),5); bt.add(VV,FF,.4)
    berembang(3.3,13.5,6.6,3.5,1,42000); berembang(-6.3,16,6.4,3.4,2,32000); berembang(9.8,17,7.2,3.8,3,24000); berembang(-13,21,8,4.2,5,20000); berembang(-.9,25,6.6,3.8,6,18000); berembang(6,29,8,4.5,7,14000); berembang(15,27,9,5,8,14000); berembang(-9,31,9,5,9,12000); berembang(-19,30,9,5,10,12000)
    X,Y=np.meshgrid(np.linspace(-60,60,160),np.linspace(14,70,60)); Z=-.35+.9*sstep(15,24,Y+3*fbm(np.stack([X*.15,0*X,0*X],-1),3,4))+.3*fbm(np.stack([X*.4,Y*.4,0*X],-1),3,2); mesh('tebing',np.stack([X,Y,Z],-1).reshape(-1,3),grid(60,160),mat_ground(.5,0))
    for k in range(70):   # nipah di tebing
        x=g.uniform(-28,28); y=g.uniform(18.5,27); fern(bf,np.array([x,y,-.1]),9,g.uniform(1.4,3.8),k+200,(.025,.06,.025),16,g.uniform(1.,1.9))
    bt.obj('pokok',mat_bark('kulit',.3,2.)); bf.obj('daun',mat_foliage('daun',.35,.35,0.))
    w=world((.004,.011,.026),(.030,.080,.115),(.002,.005,.006),.8); tt_=w.node_tree; n=N(tt_); bgn=[x for x in tt_.nodes if x.type=='BACKGROUND'][0]; src=bgn.inputs[0].links[0].from_socket
    gen=n('TexCoord').outputs['Generated']; vo=n('TexVoronoi',{'Vector':gen,'Scale':95.}); st=n.math('MULTIPLY',n.math('POWER',n.math('SUBTRACT',1.,n.math('MULTIPLY',vo.outputs[0],9.),clamp=True),2.),n.math('POWER',n('SeparateColor',{0:vo.outputs[1]}).outputs[0],5.))
    cl=n('TexNoise',{'Vector':n('Mapping',{0:gen,'Scale':(1,1,3.5)}),'Scale':2.6,'Detail':6.}); sky=n.mix(n.ramp(cl.outputs[0],(.42,0.),(.72,.6)),src,(.030,.065,.095)); sky=n.mix(1.,sky,n.mix(n.math('MULTIPLY',st,1.),(0,0,0),(1.2,1.4,1.7)),'ADD'); tt_.links.new(sky,bgn.inputs[0])
    light('SUN',(0,0,20),.55,(.5,.75,1.),.02,(6,16,0)); light('AREA',(-14,8,13),1700,(.45,.72,1.),5,(1,15,3))
    Ls=[light('POINT',(x,y,z),13*H,(.85,1.,.22),.9) for x,y,z,H in cores[:5]]; [setattr(l,'visible_glossy',False) for l in Ls]; base=[l.data.energy for l in Ls]
    cam=camera(28,None); P=np.concatenate(pts)
    def pulse(T): x=(T*1.35)%1; return math.exp(-((x-.28)/.15)**2)
    def up(t,T):
        aim(cam,(-1.5+1.3*t,-1.6+.9*t,.95+.12*t),(-.35+.6*t,12,2.55),0)
        for nm,v in (('time',T*.35),('ring',.15+T*1.55),('ringa',1.6*math.exp(-T*.8))): mw.node_tree.nodes[nm].outputs[0].default_value=v
        for l,b in zip(Ls,base): l.data.energy=b*(.10+1.0*pulse(T))
    up.fire=P; return cam,up

# ============ 5: Rafflesia timelapse ============
def shot5():
    g=np.random.default_rng(15); np.random.seed(5)
    zf=lambda x,y: .16*fbm(np.stack([x*.5,y*.5,0*x],-1),4,12)+.02*np.hypot(x,y)*.6
    X,Y=np.meshgrid(np.linspace(-9,9,260),np.linspace(-4,16,260)); mesh('tanah',np.stack([X,Y,zf(X,Y)-.03],-1).reshape(-1,3),grid(260,260),mat_ground(1.6))
    b=Build(); litter(b,g,13000,(-5,5),(-3,7),zf,(.12,.31),.05); b.obj('serasah',mat_foliage('serasah',.12,.55,.7,.3))
    bt=Build(); tree(bt,(-2.9,4.6,-.1),.55,12,6,2.,2.6,3); tree(bt,(3.6,6.2,-.1),.6,12,5,2.,3.,8); tree(bt,(.5,10,-.1),.45,12,5,1.5,2,9); tree(bt,(-5.8,9,-.1),.5,12,5,1.5,2,10); tree(bt,(6.5,11,-.1),.5,12,5,1.5,2,12)
    t=np.linspace(0,1,120); 
    for k,(ys,am,r) in enumerate([(.75,.25,.085),(1.5,-.3,.06),(-.5,.18,.035)]):   # liana Tetrastigma (perumah)
        P=np.stack([-6+12*t,ys+am*np.sin(t*7+k)+.1*np.sin(t*23),.07+.06*np.sin(t*11+k)+zf(-6+12*t,ys+am*np.sin(t*7+k))],-1); V,F=tube(P,r*(1+.12*np.sin(t*50)),12); bt.add(V,F,.5)
    bt.obj('pokok',mat_bark('kulit',.5,3.))
    bm=Build(); px,py=g.uniform(-3,3,70000),g.uniform(-2.5,4,70000); k=(fbm(np.stack([px*1.1,py*1.1,0*px],-1),3,31)>.10); px,py=px[k],py[k]; moss(bm,np.stack([px,py,zf(px,py)],-1),np.tile([0,0,1.],(len(px),1)),.07,3); bm.obj('lumut',mat_foliage('lumut',.4,.55,0.))
    fo=[]
    for i,(x,y,s) in enumerate([(-2.6,1.6,1.1),(2.7,1.9,1.2),(-1.4,3.6,1.1),(1.6,3.9,1.2),(-3.9,3.,1.5),(4.2,3.6,1.5),(0,6.5,1.5),(2.3,-.9,.6),(-2.5,-.7,.7)]):
        bf=Build(); fern(bf,np.zeros(3),10,s,i+30); o=bf.obj('pakis',mat_foliage('daun',.35,.32) if i==0 else bpy.data.materials['daun']); o.location=(x,y,float(zf(np.array(x),np.array(y)))-.02); fo.append(o)
    cb,gb=Build(),Build(); C=[]
    for i,(cx,cy,n,s) in enumerate([(-1.75,.95,8,.11),(1.95,.7,9,.11),(-2.9,2.6,10,.15),(1.1,2.9,9,.14),(3.3,2.9,9,.15),(-.6,4.9,10,.16),(-1.9,-.6,5,.08)]):
        for k in range(n):
            x,y=cx+g.normal()*.17,cy+g.normal()*.12; ss=s*g.uniform(.5,1.2); mushroom(cb,gb,(x,y,float(zf(np.array(x),np.array(y)))),ss*g.uniform(1.4,2.2),ss*.7,g.uniform(.3,.8),g.normal(size=2)*.2,i*30+k,(0,0),1.,26,16)
        C.append((cx,cy,.3,n*s))
    m1=mat_glow('topi',(.02,1.,.38),.7,(.40,.46,.38)); m2=mat_glow('insang',(.02,1.,.38),1.2,(.4,.5,.4),True); cb.obj('topi',m1); gb.obj('insang',m2)
    Ls=[light('POINT',(x,y,z+.1),e*7,(.16,1.,.5),.12) for x,y,z,e in C]
    # --- bunga ---
    m,tr=nt('kelopak'); n=N(tr); lv=n('SeparateXYZ',{0:n.attr('luv').outputs['Vector']}); wart=lv.outputs[2]; nz=n('TexNoise',{'Vector':n('CombineXYZ',{0:lv.outputs[0],1:lv.outputs[1]}),'Scale':16.,'Detail':7.})
    red=n.ramp(nz.outputs[0],(.3,(.075,.008,.006)),(.55,(.21,.022,.012)),(.75,(.34,.055,.026))); c=n.mix(wart,red,n.ramp(nz.outputs[0],(.3,(.40,.19,.11)),(.7,(.62,.38,.25))))
    bp=n('Bump',{'Strength':.5,'Distance':.02,'Height':nz.outputs[0]}); p=n('BsdfPrincipled',{'Base Color':c,'Roughness':.55,'Specular IOR Level':.35,'Normal':bp}); tl=n('BsdfTranslucent',{0:n.mix(1.,c,(1.2,.8,.6),'MULTIPLY')}); n.out(n('MixShader',{0:.14,1:p,2:tl})); mk=m
    nu,nv=72,64; U,Vv=np.meshgrid(np.linspace(0,1,nu),np.linspace(-1,1,nv),indexing='ij'); R0=.40; LEN=1.02; WID=.68
    wp=[]   # ketuat: pusat rawak jarak minimum
    gg=np.random.default_rng(2)
    while len(wp)<84:
        q=np.array([gg.uniform(.06,.96),gg.uniform(-.92,.92)])
        if all(math.hypot((q[0]-a[0])*LEN,(q[1]-a[1])*WID)>.080 for a in wp): wp.append([*q])
    wp=np.array(wp); wr=gg.uniform(.016,.052,len(wp)); D=np.min(np.hypot((U[...,None]-wp[:,0])*LEN,(Vv[...,None]-wp[:,1])*WID)/wr*(1+.55*noise(np.stack([U*17,Vv*12,0*U],-1),4))[...,None],-1); W=sstep(1.2,.5,D)
    def petal(k,o,grow):
        """o 0 kuncup..1 mekar"""
        s=np.linspace(0,1,nu); oo=np.clip(o*1.25-.25*(s[::-1]),0,1); oo=oo*oo*(3-2*oo)      # pangkal dahulu, hujung menyusul
        th_c=np.pi*(.30+.80*s); th_o=.52-.88*s**.8+.18*np.sin(k*2.1)*s; th=th_c*(1-oo)+th_o*oo
        Lr=LEN*(.78+.22*o)*grow; ds=Lr/(nu-1); rr=R0*grow*(.80+.20*o)+np.r_[0,np.cumsum(np.cos(th)*ds)[:-1]]; zz=.34*grow+np.r_[0,np.cumsum(np.sin(th)*ds)[:-1]]
        w=WID*grow*(.72+.28*o)*(np.sin(np.pi*(s*.74+.16))**.55)*np.where(s>.66,np.sqrt(np.clip(1-((s-.66)/.342)**2.3,0,1)),1.)
        lat=Vv*w[:,None]; O=oo[:,None]; rc=np.maximum(rr,.03*grow)[:,None]; ph=np.clip(lat/rc,-1.0,1.0)*1.0; kap=.30; a=lat*kap; tx=(1-O)*rc*np.sin(ph)+O*np.sin(a)/kap; dn=O*(1-np.cos(a))/kap; wrap=(1-O)*rc*(1-np.cos(ph))
        nr,nzv=-np.sin(th)[:,None],np.cos(th)[:,None]       # normal (dalam satah jejari)
        sg=-1.                                               # closed: lengkung ke arah paksi
        rP=rr[:,None]-wrap-nr*dn*.6; zP=zz[:,None]-nzv*dn*.6
        layer=.052*ph*(1-O)*(1-.6*U)*grow
        th_=.045*np.sin(np.pi*np.clip(U*1.0,0,1))**.5; bumpy=.014*W*(.4+.6*o)+.03*fbm(np.stack([U*3,Vv*2,0*U+k],-1),3,k)*o
        base=(rP+nr*layer,zP+nzv*layer); off=layer+bumpy*grow; rP=rP+nr*off; zP=zP+nzv*off
        az=k/5*TAU+np.pi/2+.25; er=np.array([np.cos(az),np.sin(az),0]); et=np.array([-np.sin(az),np.cos(az),0]); P=rP[...,None]*er+tx[...,None]*et+zP[...,None]*[0,0,1.]
        nrm=(nr[...,None]*er+nzv[...,None]*[0,0,1.]); edge=(1-np.abs(Vv)**6)*(1-U**8); Q=base[0][...,None]*er+tx[...,None]*et+base[1][...,None]*[0,0,1.]-nrm*(.045*grow*edge+.004)[...,None]
        return np.concatenate([P.reshape(-1,3),Q.reshape(-1,3)])
    F0=grid(nu,nv); FF=np.concatenate([F0,F0[:,::-1]+nu*nv]); lu=np.stack([U,Vv*.6,W],-1).reshape(-1,3); lu=np.concatenate([lu,lu*[1,1,0.06]-[0,0,.0]])
    pet=[mesh('kelopak%d'%k,petal(k,0,1),FF,mk,np.ones((2*nu*nv,3)),lu+[k*3.,0,0]) for k in range(5)]
    # diafragma: mangkuk dgn bukaan + jendela pucat di dalam
    s=np.linspace(0,1,40); na=100
    pr=np.interp(s,[0,.18,.40,.62,.80,.92,1.],[.20,.40,.50,.47,.34,.245,.225]); pz=np.interp(s,[0,.18,.40,.62,.80,.92,1.],[.0,.06,.24,.42,.515,.525,.49])
    from numpy import convolve
    for _ in range(2): pr[1:-1]=convolve(pr,[.25,.5,.25],'valid'); pz[1:-1]=convolve(pz,[.25,.5,.25],'valid')
    BV,BF=revolve(pr,pz,na); an=np.tile(np.arange(na)/na*TAU,40); sr=np.repeat(s,na); q=np.stack([an/TAU*26,sr*9],-1); iq=np.floor(q); jit=np.stack([_hash(iq[:,0].astype(np.int64),iq[:,1].astype(np.int64),0*iq[:,0].astype(np.int64),5),_hash(iq[:,0].astype(np.int64),iq[:,1].astype(np.int64),1+0*iq[:,0].astype(np.int64),5)],-1)*.5+.25
    bw=sstep(.42,.22,np.hypot(*(q-iq-jit).T))*(sr>.35)*(sr<.93); BL=np.stack([an,sr,bw*.9+.55*sstep(.93,1.,sr)],-1); BV=BV*(1+.03*bw[:,None])
    bowl=mesh('diafragma',BV,BF,mk,np.ones_like(BV),BL)
    ib=Build(); dv,df=revolve(np.array([.001,.26,.30,.27]),np.array([.30,.31,.285,.2]),48); ib.add(dv,df,1,[.5,.2,.15]); sp,spf=revolve(np.array([.018,.016,.010,.0005]),np.array([0,.05,.09,.115]),8)
    for rr_,nn in ((0.,1),(.07,6),(.14,11),(.21,16)):
        for j in range(nn): a=j/nn*TAU+rr_*9; ib.add(sp*[1,1,g.uniform(.8,1.2)]+[rr_*math.cos(a),rr_*math.sin(a),.30],spf,1,[j*.3,rr_,.55])
    disk=ib.obj('cakera',mk)
    # braktea gelap di pangkal kuncup
    m,tr=nt('braktea'); n=N(tr); nz=n('TexNoise',{'Scale':9.,'Detail':6.}); n.out(n('BsdfPrincipled',{'Base Color':n.ramp(nz.outputs[0],(.3,(.012,.007,.005)),(.7,(.075,.035,.02))),'Roughness':.55,'Normal':n('Bump',{'Strength':.7,'Distance':.02,'Height':nz.outputs[0]})}))
    br=Build(); V,F,L=leaf(12,9,.42,-.55,.35,wave=.06)
    for j in range(13): a=j/13*TAU; br.scatter(V,F,np.array([[.24*math.cos(a),.24*math.sin(a),.0]]),(rotz(a-np.pi/2)@rotx(.35+.25*(j%2)))[None],[[.52+.1*(j%3)]*3],[(1,1,1)],L)
    bro=br.obj('braktea',m)
    il=light('POINT',(0,0,.55),0,(1.,.45,.25),.12)
    world((.012,.03,.05),(.03,.07,.095),(.004,.007,.008),.9)
    key=light('SPOT',(-5,7,9),6500,(.5,.75,1.),.35,(0,0,.3),.55,.7); light('AREA',(2.5,-4.5,4.5),150,(.80,.90,1.),3.2,(0,0,.4)); rim=light('SPOT',(5,6,5),3600,(.45,.75,1.),.4,(0,0,.5),.5,.7)
    cam=camera(40,1.1)
    def up(t,T):
        o=ease((t-.10)/.68); grow=.74+.10*ease(t/.25)+.16*o
        for k,ob in enumerate(pet):
            ok=min(1,max(0,(t-.10-.045*[0,3,1,4,2][k])/.60)); ok=ok*ok*(3-2*ok); ok=min(1,ok+.012*math.sin(T*9+k*2)*ok*(1-ok)*4); setverts(ob,petal(k,ok,grow))
        s=grow*.98; bowl.scale=(s*.92,s*.92,s*(.72+.28*o)); disk.scale=(s*.92,s*.92,s*(.72+.28*o)); bro.scale=(s*(1.05+.2*o),s*(1.05+.2*o),s*(1.-.5*o)); il.data.energy=3.0*o
        a=-1.0+1.9*t; key.location=(7*math.sin(a),6.5,9); key.rotation_quaternion=(Vector((0,0,.3))-key.location).to_track_quat('-Z','Y'); key.data.energy=6500*(.85+.18*noise(np.array([T*5.,0,0]),3))
        for i,f in enumerate(fo): f.rotation_euler=(.05*noise(np.array([T*3.,i*9.,0]),1),.05*noise(np.array([T*3.,i*9.,5.]),2),0)
        e=ease(t); az=-.30+.42*e; d=4.9-.55*e; aim(cam,(d*math.sin(az),-d*math.cos(az),1.75+.75*e),(0,.1,.42-.06*e),0,d-.25)
    return cam,up

SHOTS={1:(shot1,4.6),2:(shot2,4.0),3:(shot3,4.0),4:(shot4,4.9),5:(shot5,6.4),6:(shot6,6.2)}; FPS=24
STEP={1:2,2:1,3:1,4:2,5:1,6:2}   # bingkai antara diisi oleh reprojeksi dalam post.py
