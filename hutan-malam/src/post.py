"""EXR -> bingkai akhir: kabus, sinar bulan, kelip-kelip, bloom, grading, butiran filem."""
import sys,os,json,math,glob,numpy as np,OpenEXR
from scipy.ndimage import gaussian_filter,zoom,median_filter,map_coordinates
FPS=24
def load(p):
    f=OpenEXR.File(p); ch={}
    for part in f.parts:
        for k,c in part.channels.items(): ch[k]=c.pixels
    g=lambda *s: next((np.asarray(ch[k],np.float32) for k in ch if any(k.endswith(x) for x in s)),None)
    c=g('Combined.RGB','Combined.RGBA','Combined')
    if c is None: c=np.stack([g('Combined.R'),g('Combined.G'),g('Combined.B')],-1)
    z=g('Depth.Z','Depth.V','Depth'); z=z if z.ndim==2 else z[...,0]
    return np.nan_to_num(c[...,:3]).copy(),np.clip(z,0,1e4)
def vn(x,y,s=0):
    """value noise 2D ringan"""
    i=np.floor(x).astype(int); j=np.floor(y).astype(int); fx,fy=x-i,y-j; fx=fx*fx*(3-2*fx); fy=fy*fy*(3-2*fy)
    h=lambda a,b:(np.sin(a*127.1+b*311.7+s*74.7)*43758.5453)%1
    return (h(i,j)*(1-fx)+h(i+1,j)*fx)*(1-fy)+(h(i,j+1)*(1-fx)+h(i+1,j+1)*fx)*fy
# kabus: warna, kepadatan, mula ; bulan: posisi skrin (u,v dari atas), kekuatan
CFG={1:dict(fog=(.027,.080,.108),k=.062,z0=3.3,moon=(.30,-.12),ray=.42,exp=1.35,fire=(70,(-3.5,3.5),(.5,11),(.15,2.6))),
     2:dict(fog=(.010,.042,.056),k=.05,z0=11.5,moon=(.15,-.3),ray=.16,exp=1.15,fire=(46,(-7,7),(1.5,12),(.2,4.5))),
     3:dict(fog=(0,0,0),k=0,z0=1,moon=(.7,-.2),ray=.12,exp=1.15,fire=None),
     4:dict(fog=(.022,.058,.080),k=.020,z0=9.,moon=(.25,-.2),ray=.15,exp=1.35,fire=None),
     5:dict(fog=(.035,.095,.125),k=.085,z0=5.2,moon=(.3,-.2),ray=.32,exp=1.3,fire=None)}
CFG[6]=dict(CFG[1],fire=(130,(-3.5,3.5),(.2,11),(.15,2.8)))
AMBER=np.array([.95,1.,.16])
def project(P,meta,w,h):
    M=np.linalg.inv(np.array(meta['M'])); q=np.c_[P,np.ones(len(P))]@M.T; z=-q[:,2]; f=meta['lens']/36*w
    return w/2+f*q[:,0]/np.maximum(z,1e-3),h/2-f*q[:,1]/np.maximum(z,1e-3),z
def splat(img,x,y,r,col):
    h,w,_=img.shape; R=int(math.ceil(r*3+1)); x0,x1,y0,y1=max(0,int(x)-R),min(w,int(x)+R+1),max(0,int(y)-R),min(h,int(y)+R+1)
    if x0>=x1 or y0>=y1: return
    yy,xx=np.mgrid[y0:y1,x0:x1]; d2=(xx-x)**2+(yy-y)**2
    img[y0:y1,x0:x1]+=np.exp(-d2/(2*r*r))[...,None]*col
def sstep(x): x=np.clip(x,0,1); return x*x*(3-2*x)
def disc(img,x,y,r,col):
    h,w,_=img.shape; R=int(r+2); x0,x1,y0,y1=max(0,int(x)-R),min(w,int(x)+R+1),max(0,int(y)-R),min(h,int(y)+R+1)
    if x0>=x1 or y0>=y1: return
    yy,xx=np.mgrid[y0:y1,x0:x1]; d=np.hypot(xx-x,yy-y)/r; img[y0:y1,x0:x1]+=(sstep((1-d)*min(r*.5,2.6))*(.75+.25*np.clip(d,0,1)**2))[...,None]*col
def pulse(T): x=(T*1.35)%1; return math.exp(-((x-.28)/.15)**2)
def swarm(cfg,T,seed):
    n,rx,ry,rz=cfg; g=np.random.default_rng(seed); u=g.random((n,8)); ph=u[:,3:6]*6.28; fr=.35+.7*u[:,6]
    P=np.stack([rx[0]+(rx[1]-rx[0])*u[:,0]+.45*np.sin(T*fr+ph[:,0])+.15*np.sin(T*2.3*fr+ph[:,1]),ry[0]+(ry[1]-ry[0])*u[:,1]+.35*np.cos(T*fr*.9+ph[:,1]),rz[0]+(rz[1]-rz[0])*u[:,2]**1.5+.18*np.sin(T*fr*1.4+ph[:,2])],-1)
    b=np.clip(np.sin(T*(1.6+1.2*u[:,7])+ph[:,0]*3)*.5+.62,0,1)**3; return P,b
CACHE={}
def key(d,s,f):
    q=(d,s,f)
    if q not in CACHE:
        if len(CACHE)>5: CACHE.pop(next(iter(CACHE)))
        c,z=load(f'{d}/s{s}_{f:04d}.exr'); CACHE[q]=(c,z,json.load(open(f'{d}/s{s}_{f:04d}.json')))
    return CACHE[q]
def slerpM(A,B,a):
    M=A*(1-a)+B*a; q,_=np.linalg.qr(M[:3,:3]); q=q*np.sign((q*M[:3,:3]).sum(0)); M[:3,:3]=q; return M
def warp(src,Mt,w,h,ff):
    """tarik bingkai kunci ke kamera sasaran guna kedalaman (lelaran titik tetap)"""
    c,z,m=src; z=median_filter(np.minimum(z,300),3); Ms=np.linalg.inv(np.array(m['M'])); y,x=np.mgrid[0:h,0:w].astype(np.float32); dv=np.stack([(x-w/2)/ff,-(y-h/2)/ff,-np.ones_like(x)],-1)@Mt[:3,:3].T; zt=z
    for _ in range(3):
        P=(Mt[:3,3]+dv*zt[...,None])@Ms[:3,:3].T+Ms[:3,3]; zs=np.maximum(-P[...,2],1e-3); xs=w/2+ff*P[...,0]/zs; ys=h/2-ff*P[...,1]/zs; zk=map_coordinates(z,[ys,xs],order=1,mode='nearest'); zt=np.maximum(zt+(zk-zs),.05)
    sg=(5. if m['lens']>60 else 1.6)*w/1120; xs=x+gaussian_filter(xs-x,sg); ys=y+gaussian_filter(ys-y,sg)
    bad=np.clip(np.abs(zk-zs)/(zs*.02)-.5,0,1)+((xs<0)|(xs>w-1)|(ys<0)|(ys>h-1)); W=gaussian_filter(np.maximum(1-bad,0),sg)+.004
    return np.stack([map_coordinates(c[...,i],[ys,xs],order=3 if i<3 else 1,mode='nearest',prefilter=True) for i in range(3)],-1),zt,W
def gather(d,s,f):
    R=[g for g in range(f-2,f+3) if os.path.exists(f'{d}/s{s}_{g:04d}.exr')]
    if s in (2,3,5) or len(R)<2: return key(d,s,f)
    if f in R: meta=key(d,s,f)[2]
    else:
        a=max(g for g in R if g<f); b=min(g for g in R if g>f); A,B=key(d,s,a)[2],key(d,s,b)[2]; r=(f-a)/(b-a); meta=dict(M=slerpM(np.array(A['M']),np.array(B['M']),r).tolist(),lens=A['lens'],t=A['t']*(1-r)+B['t']*r,T=f/FPS)
    h,w,_=key(d,s,R[0])[0].shape; ff=meta['lens']/36*w; Mt=np.array(meta['M']); C=Z=W=0
    for g in R:
        kk=key(d,s,g); wt={0:2.,1:1.,2:.9}[abs(g-f)]
        if f not in R and abs(g-f)>1: continue
        if g==f: c,z,q=kk[0],np.minimum(kk[1],300),np.ones((h,w))
        else: c,z,q=warp(kk,Mt,w,h,ff)
        q=q*wt; C=C+c*q[...,None]; Z=Z+z*q; W=W+q
    return np.maximum(C/W[...,None],0).astype(np.float32),(Z/W).astype(np.float32),meta
def frame(d,s,f,out=(1920,1080)):
    c,z,meta=gather(d,s,f); c=c.copy(); C=CFG[s]; h,w,_=c.shape; T=meta['T']; t=meta['t']; k=w/1280
    zb=gaussian_filter(median_filter(np.minimum(z,80),max(3,int(5*k)|1)),(1.6 if s not in (2,) else 9)*k); y,x=np.mgrid[0:h,0:w]; u=x/w; v=y/h
    ox,oy,_=project(np.array([[0,8,1.]]),meta,w,h); px=(ox[0]-w/2)/w
    a=1-np.exp(-C['k']*np.maximum(zb-C['z0'],0)); a=np.where(zb>70,.25,a) if s==4 else a; mx,my=C['moon']; mx+=px*.5
    md=np.hypot((u-mx)*1.5,v-my); hal=np.exp(-md*1.9)
    n=.5*vn(u*3-px*3+T*.05,v*4+T*.02,1)+.5*vn(u*7-px*7-T*.07,v*9,2)
    low=np.exp(-((v-.56)/.2)**2); fog=np.array(C['fog'])*((.45+1.5*hal+.5*low)*(.55+.9*n))[...,None]
    c=c*(1-a[...,None]*.92)+fog*a[...,None]
    # sinar bulan
    ang=np.arctan2((u-mx)*16/9,v-my); r=.55*vn(ang*13+T*.05,0*ang+T*.16,3)+.45*vn(ang*31-T*.04,0*ang+T*.2,4); r=np.clip((r-.25)/.6,0,1)**1.5
    gate=(1-np.exp(-np.maximum(zb-C['z0']*.55,0)*.28)) if C['k'] else .8*np.ones_like(u)
    c+=np.array([.20,.46,.62])[None,None]*(r*np.exp(-md*1.45)*gate*C['ray']*.42)[...,None]
    fl=np.zeros_like(c)
    if s==4:
        c*=.74
        P=np.load(f'{d}/fire4.npy'); g=np.random.default_rng(0); ph=g.normal(size=len(P))*.030; am=.25+1.5*g.random(len(P))**2.2; jt=g.normal(size=(len(P),3))*.03
        P=P+jt*np.sin(T*2+ph[:,None]*200); X,Y,Z=project(P,meta,w,h)
        for i in range(len(P)):
            if Z[i]<.5 or not(0<=X[i]<w and 0<=Y[i]<h): continue
            b=am[i]*(.05+pulse(T+ph[i]))
            if z[int(Y[i]),int(X[i])]<Z[i]-1.1: b*=.25
            rd=max(.75,13/Z[i])*k*1.1; splat(fl,X[i],Y[i],rd,AMBER*b*3.0); splat(fl,X[i],Y[i],rd*5.5,AMBER*b*.030)
        # pantulan: titik kilau melintang atas riak (hanya pada piksel air, tinggi dunia ~0)
        M=np.array(meta['M']); ff=meta['lens']/36*w; dv=np.stack([(x-w/2)/ff,-(y-h/2)/ff,-np.ones_like(u)],-1)@M[:3,:3].T; hz=M[2,3]+dv[...,2]*z; water=(np.abs(hz)<.12)&(z<60)
        rf=np.zeros_like(c); Q=P*[1,1,-1]; X,Y,Z=project(Q,meta,w,h); gr=np.random.default_rng(7); G=gr.normal(size=(len(P),7,2)); pz_=gr.random((len(P),7))*6.28
        for i in range(len(P)):
            if Z[i]<.5 or P[i,1]>27: continue
            b=am[i]*(.05+pulse(T+ph[i]))
            for q in range(7):
                tw=max(0,math.sin(T*(3+q*.4)+pz_[i,q]))
                if tw<.05: continue
                xx=X[i]+G[i,q,0]*3.2*k; yy=Y[i]+G[i,q,1]*17*k
                if not(2<=xx<w-2 and 2<=yy<h-2) or not water[int(yy),int(xx)]: continue
                xi,yi=int(xx),int(yy); wd=max(1,int(round(2.2*k))); rf[yi,xi-wd:xi+wd+1]+=AMBER*b*tw*1.0*min(1.,13/Z[i])**2
        c+=gaussian_filter(rf,(.7*k,1.9*k,0))*1.5
    if C['fire']:
        P,b=swarm(C['fire'],T+(50 if s==6 else 0),s); X,Y,Z=project(P,meta,w,h); foc={1:4.2,6:3.6,2:10.2}[s]; ap={1:.011*k*1280/36*.9,6:.35*k,2:10.*k}[s]
        for i in range(len(P)):
            if Z[i]<.35 or not(-60<X[i]<w+60 and -60<Y[i]<h+60) or b[i]<.02: continue
            xi,yi=min(max(int(X[i]),0),w-1),min(max(int(Y[i]),0),h-1); occ=z[yi,xi]<Z[i]-.1
            if occ: continue
            coc=(26. if s!=2 else 70.)*k*abs(1/Z[i]-1/foc)*(1 if s!=2 else 2.2); core=max(.9*k,7*k/Z[i]*(1 if s!=2 else 1.3))
            if coc>2.2*k: disc(fl,X[i],Y[i],coc+core,AMBER*b[i]*min(1.6,26*k*k*3/(coc+core)**2+.10)); 
            else: splat(fl,X[i],Y[i],core,AMBER*b[i]*3.2)
            splat(fl,X[i],Y[i],min(core*9+coc,46*k),AMBER*b[i]*.030)
    c=c+fl
    # bloom
    br=np.maximum(c-.35,0); sm=br[::2,::2] if h>400 else br
    q=h/sm.shape[0]; bl=sum(wt*gaussian_filter(sm,(sg*k/q,sg*k/q,0)) for sg,wt in ((4,.20),(14,.17),(44,.16)))
    if q!=1: bl=zoom(bl,(h/bl.shape[0],w/bl.shape[1],1),order=1)
    c=(c+bl)*C['exp']
    # grading filmik
    c=np.maximum(c,0); L=c.mean(-1,keepdims=True); c=L+(c-L)*1.16
    A=c*1.55; c=(A*(2.51*A+.03))/(A*(2.43*A+.59)+.14); c=np.clip(c,0,1)**(1/2.2)
    sh=np.array([-.010,.004,.014]); Lg=c.mean(-1,keepdims=True); c=c+sh*(1-Lg)**2
    vg=1-.42*np.clip(np.hypot((u-.5)*1.25,(v-.5)*1.05)/.78,0,1)**2.6; c=c*vg[...,None]
    from PIL import Image
    im=Image.fromarray((np.clip(c,0,1)*255+.5).astype(np.uint8))
    if out and out!=(w,h):
        from PIL import ImageFilter
        im=im.resize(out,Image.LANCZOS).filter(ImageFilter.UnsharpMask(1.6,55,2))
    return np.asarray(im).astype(np.float32)
def grain(a,f):
    g=np.random.default_rng(f); h,w,_=a.shape; n=gaussian_filter(g.normal(size=(h,w)).astype(np.float32),.6)*1.5; L=a.mean(-1)/255; return np.clip(a+(n*3.0*(1.05-L))[...,None],0,255)
if __name__=='__main__':
    from PIL import Image
    d,o=sys.argv[1:3]
    for p in sys.argv[3:]:
        s,f=map(int,p.split(':')); Image.fromarray(frame(d,s,f,None).astype(np.uint8)).save(f'{o}/p{s}_{f:04d}.png')
