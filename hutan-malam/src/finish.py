"""python finish.py <exr_dir> <png_dir> <shot[,shot]> : bingkai 1080p akhir"""
import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import post,numpy as np; from PIL import Image
DUR={1:4.6,2:4.0,3:4.0,4:4.9,5:6.4,6:6.2}; d,o=sys.argv[1:3]; os.makedirs(o,exist_ok=True); rng=[int(x) if x else None for x in (sys.argv[4] if len(sys.argv)>4 else '::').split(':')]
for s in map(int,sys.argv[3].split(',')):
    n=round(DUR[s]*24)
    for f in range(n)[slice(*rng)]:
        p=f'{o}/{s}_{f:04d}.jpg'
        if os.path.exists(p): continue
        a=post.frame(d,s,f); fade=1.
        if s==1: fade=min(1,(f+1)/14)
        if s==6: fade=min(1,(n-1-f)/16)
        Image.fromarray((post.grain(a*fade,s*1000+f)+.5).astype(np.uint8)).save(p+'.tmp','JPEG',quality=96,subsampling=0); os.replace(p+'.tmp',p)
