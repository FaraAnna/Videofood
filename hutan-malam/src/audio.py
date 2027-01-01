"""Runut bunyi 100% sintetik + VO. python audio.py <folder_vo> <out.wav>"""
import sys,numpy as np,soundfile as sf
from scipy.signal import butter,sosfilt,sosfiltfilt,fftconvolve,resample_poly
SR=44100; DUR=[4.6,4.0,4.0,4.9,6.4,6.2]; ST=np.r_[0,np.cumsum([round(d*24)/24 for d in DUR])]; TOT=ST[-1]; n=int(TOT*SR); t=np.arange(n)/SR; g=np.random.default_rng(1)
def bp(x,a,b,o=2): return sosfilt(butter(o,[a,b],'band',fs=SR,output='sos'),x)
def lp(x,a,o=2): return sosfilt(butter(o,a,'low',fs=SR,output='sos'),x)
def env(pts): p=np.array(pts); return np.interp(t,p[:,0],p[:,1])
mix=np.zeros((n,2)); send=np.zeros((n,2))
def put(x,at,gain=1,pan=0,rv=.3):
    i=int(at*SR); 
    if i>=n or i<0: return
    x=x[:n-i]; a=(pan+1)*np.pi/4; s=np.stack([x*np.cos(a),x*np.sin(a)],1)*gain; mix[i:i+len(x)]+=s; send[i:i+len(x)]+=s*rv
def add(x,gain,pan=0,rv=.1): put(x,0,gain,pan,rv)
S=lambda k:ST[k-1]
# --- ambien hutan: desir angin + cengkerik berlapis (perlahan semasa makro titisan)
duck=env([(0,0),(.8,1),(S(2),1),(S(2)+.4,.6),(S(3),.5),(S(3)+.3,.22),(S(4)-.3,.22),(S(4)+.3,.85),(S(5),.8),(S(5)+.4,.5),(S(6)-.2,.5),(S(6)+.5,1),(TOT-.9,1),(TOT,0)])
for p in (-.7,.7): add(lp(g.normal(size=n),420)*(.7+.3*np.sin(t*.7+p*3))*duck,.10,p); add(bp(g.normal(size=n),2500,6000)*duck*(.6+.4*np.sin(t*.45+p)),.007,p)
for f,r,du,am,p in [(4150,15.,.45,.020,-.6),(4780,19.,.5,.015,.65),(3620,11.,.4,.014,.25),(5600,31.,.6,.008,-.25),(2950,7.3,.30,.012,.85)]:
    ph=(t*r+g.random())%1; e=np.clip(np.sin(np.pi*np.clip(ph/du,0,1)),0,1)**1.5; ch=np.clip(np.sin(t*TAU*(.35+.1*g.random())+g.random()*6)*3+1.6,0,1) if False else np.clip(np.sin(t*2*np.pi*(.33+.12*g.random())+g.random()*6)*3+1.7,0,1)
    add(np.sin(2*np.pi*f*t+.6*np.sin(2*np.pi*r*t))*e*ch*duck,am*2.0,p,.25)
# --- katak pokok
def frog(f,k):
    x=np.arange(int(.10*SR))/SR; return np.concatenate([np.r_[np.sin(2*np.pi*(f*x+f*.9*x*x))*np.sin(np.pi*x/.10)**.7*(1+.5*np.sin(2*np.pi*90*x)),np.zeros(int(.055*SR))] for _ in range(k)])
for at,f,k,p in [(1.1,820,2,-.7),(2.9,640,3,.7),(3.7,830,2,-.6),(S(4)+.9,610,3,.8),(S(4)+2.9,790,2,-.8),(S(5)+1.6,620,2,.7),(S(6)+.9,820,2,-.7),(S(6)+2.6,640,3,.6)]: put(frog(f,k),at,.030,p,1.)
# burung hantu jauh
def owl():
    x=np.arange(int(.55*SR))/SR; return np.sin(2*np.pi*(390*x-25*x*x))*np.sin(np.pi*x/.55)**1.2
put(owl(),.45,.035,.5,1.6); put(owl(),S(6)+.35,.030,-.5,1.6)
# --- titisan air
def drop(f0,f1,d=.13):
    x=np.arange(int(d*2.2*SR))/SR; f=f0+(f1-f0)*(1-np.exp(-x/(.022))); return np.sin(2*np.pi*np.cumsum(f)/SR)*np.exp(-x/(d*.28))*(1-np.exp(-x/.0012))
for k in range(26):
    at=g.uniform(.3,TOT-1.); 
    if S(4)-1.6<at<S(4)+.3: continue
    put(drop(g.uniform(500,900),g.uniform(1100,2100),.08),at,g.uniform(.006,.022),g.uniform(-.9,.9),1.2)
rel=S(3)+.68*(round(4*24)-1)/24
x=np.arange(int(.35*SR))/SR; put(np.sin(2*np.pi*(1500*x+900*x*x))*np.exp(-x/.05)*.5,rel,.05,0,1.2)            # lepas dari daun
put(drop(330,1180,.30),S(4)+.02,.30,0,1.1); put(drop(620,1650,.16),S(4)+.17,.16,.15,1.1); put(drop(760,2050,.12),S(4)+.27,.07,-.1,1.1)   # jatuh ke sungai
# --- cendawan: kilauan kaca
def bell(f,d=2.4): x=np.arange(int(d*SR))/SR; return sum(a*np.sin(2*np.pi*f*m*x)*np.exp(-x*q/d) for m,a,q in ((1,1,3.2),(2.01,.45,5),(3.02,.22,7),(5.4,.10,11)))*(1-np.exp(-x/.008))
for i,(at,f) in enumerate([(.5,1174.7),(1.0,880.),(1.45,1318.5),(S(2)+.05,1174.7),(S(2)+.55,1760.),(S(2)+1.25,1318.5),(S(2)+2.1,1568.),(S(2)+2.9,1174.7),(S(3)+.3,1760.),(S(3)+1.4,1318.5),(S(6)+.1,1174.7),(S(6)+.8,1568.),(S(6)+1.7,1760.),(S(6)+2.9,1174.7)]): put(bell(f),at,.020,np.sin(i*2.3)*.6,1.8)
# --- kelip-kelip: denyut "jantung" segerak dgn pulse(T) visual
T4=t-S(4)
for k in range(8):
    at=S(4)+(k+.28)/1.35-.07
    if at<S(5)-.25:
        x=np.arange(int(.4*SR))/SR; put(np.sin(2*np.pi*(52*x+10*np.exp(-x/.03)*-.1))*np.exp(-x/.11)*(1-np.exp(-x/.006)),at,.22,0,.1); put(bell(2349.3,.7)+.7*bell(2793.8,.7),at+.02,.011,(-1)**k*.5,1.6)
# --- Rafflesia: regangan kelopak + rendaman rendah naik
i0=S(5)
for k in range(46):
    u=g.beta(2,2); at=i0+.5+u*3.9; d=g.uniform(.05,.22); x=np.arange(int(d*SR))/SR; f=g.uniform(140,420); w=lp(bp(g.normal(size=len(x)+2000),f,f*2.4)[2000:],1400)*np.sin(np.pi*x/d)**2*(.5+.5*np.sign(np.sin(2*np.pi*g.uniform(25,70)*x))); put(w,at,.20,g.uniform(-.5,.5),.5)
sw=np.clip((t-i0)/3.6,0,1)**1.8*np.clip((i0+4.3-t)/.9,0,1)*(t>i0); add(bp(g.normal(size=n),180,900)*sw,.085,0,.5); add(np.sin(2*np.pi*55*t)*sw,.07)
x=np.arange(int(2.6*SR))/SR; put(np.sin(2*np.pi*(41*x+14*.25*(1-np.exp(-x/.25))))*np.exp(-x/.8)*(1-np.exp(-x/.02)),i0+3.65,.27,0,.5)
# --- muzik: pad D minor + petikan ala sape
def pad(fr,a,b,gain):
    e=np.clip((t-a)/1.5,0,1)*np.clip((b-t)/1.6,0,1); e=e*e*(3-2*e)
    for f in fr:
        for p,dt in ((-.6,.9972),(.6,1.0028),(0,1.)):
            x=sum(np.sin(2*np.pi*f*dt*h*t+h*p)/h**1.9 for h in (1,2,3,4,5)); add(x*e*(.85+.15*np.sin(t*.9+f)),gain,p,.5)
pad([73.4,146.8,220.,349.2],0,S(3)+.8,.014); pad([58.3,116.5,233.1,293.7],S(3)-.6,S(4)+.9,.013); pad([65.4,130.8,196.,329.6],S(4)-.3,S(5)+.9,.014); pad([73.4,110.,220.,293.7],S(5)-.3,S(5)+4.2,.014); pad([58.3,116.5,174.6,293.7,440.],S(5)+2.9,S(6)+1.6,.016); pad([73.4,146.8,220.,370.,440.],S(6)+.2,TOT,.015)
def pluck(f,d=1.9):
    N=int(SR/f); b=lp(g.uniform(-1,1,N),3800); o=np.zeros(int(d*SR)); 
    o[:N]=b
    for i in range(N,len(o),N-1):
        L=min(N-1,len(o)-i); prev=o[i-N:i-N+L+1]; o[i:i+L]=.4975*(prev[:L]+prev[1:L+1])
    return o*np.exp(-np.arange(len(o))/SR*1.1)
D=dict(d=293.66,f=349.23,g=392.,a=440.,c=523.25,D=587.33,F=698.46)
for at,k in [(.9,'d'),(1.5,'a'),(2.4,'g'),(3.6,'f'),(S(2)+.3,'a'),(S(2)+1.5,'D'),(S(2)+2.1,'c'),(S(2)+3.2,'a'),(S(4)+.8,'g'),(S(4)+1.55,'c'),(S(4)+3.,'D'),(S(4)+3.75,'a'),(S(5)+.4,'d'),(S(5)+1.4,'f'),(S(5)+2.4,'a'),(S(5)+3.1,'c'),(S(5)+3.7,'D'),(S(5)+4.1,'F'),(S(6)+.5,'D'),(S(6)+1.5,'a'),(S(6)+2.6,'g'),(S(6)+3.5,'d')]: put(pluck(D[k]),at,.075,.25,1.)
# --- gema
L=int(2.6*SR); ir=np.stack([lp(g.normal(size=L),5200)*np.exp(-np.arange(L)/SR*2.6) for _ in range(2)],1); ir/=np.sqrt((ir**2).sum(0)); wet=np.stack([fftconvolve(send[:,c],ir[:,c])[:n] for c in (0,1)],1); mix+=wet*.55
# --- VO
VO=[.75,S(2)+.45,S(3)+.35,S(4)+.35,S(5)+.45,S(6)+.15]; v=np.zeros(n)
for i,at in enumerate(VO):
    a,sr=sf.read(f'{sys.argv[1]}/{i}.wav'); a=a/np.sqrt((a[np.abs(a)>.02]**2).mean())*.13; k=int(at*SR); e=at+len(a)/SR; print(i,'mula',round(at,2),'tamat',round(e,2),'shot tamat',round(ST[i+1],2)); a=a[:n-k]; v[k:k+len(a)]+=a
v=sosfilt(butter(2,75,'high',fs=SR,output='sos'),v); v=v+.25*lp(v,220); vr=np.stack([fftconvolve(v,ir[:,c])[:n] for c in (0,1)],1)*.055
e=np.abs(v); e=np.maximum.accumulate(e*0)+sosfiltfilt(butter(1,3.,'low',fs=SR,output='sos'),e); du=1-.45*np.clip(e/.05,0,1)
out=mix*du[:,None]*1.75+v[:,None]*1.25+vr; fd=np.clip((TOT-t)/.7,0,1)*np.clip(t/.25,0,1); out*=fd[:,None]; out=np.tanh(out*1.1)/1.1; out*=.89/np.abs(out).max(); sf.write(sys.argv[2],out,SR,subtype='PCM_16'); print('tempoh',TOT,'rms',round(20*np.log10(np.sqrt((out**2).mean())),1))
