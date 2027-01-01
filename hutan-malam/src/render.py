"""python render.py <shot> <outdir> [--frames a:b:step] [--res 1280x720] [--spp 24]"""
import sys,os,time,argparse,json,numpy as np; sys.path.insert(0,os.path.dirname(__file__))
from lib import *; import shots
from bpy_extras.object_utils import world_to_camera_view
a=argparse.ArgumentParser(); a.add_argument('shot',type=int); a.add_argument('out'); a.add_argument('--frames',default='::'); a.add_argument('--res',default='1280x720'); a.add_argument('--spp',type=int,default=24); a.add_argument('--threads',type=int,default=0); a=a.parse_args()
w,h=map(int,a.res.split('x')); sc=reset(w,h,a.spp); fn,dur=shots.SHOTS[a.shot]; n=round(dur*shots.FPS)
if a.threads: sc.render.threads_mode='FIXED'; sc.render.threads=a.threads
n_=n; t0=time.time(); cam,up=fn(); print('BUILD',round(time.time()-t0,1),flush=True); os.makedirs(a.out,exist_ok=True)
if hasattr(up,'fire'): np.save(f'{a.out}/fire{a.shot}.npy',up.fire)
sl=slice(*[int(x) if x else None for x in a.frames.split(':')]); 
L=sorted(set(range(0,n,shots.STEP[a.shot]))|{n-1}) if a.frames=='::' else range(n)[sl]
for f in L:
    p=f'{a.out}/s{a.shot}_{f:04d}'; sc.cycles.seed=f
    if os.path.exists(p+'.exr') and os.path.exists(p+'.json'): continue
    t=time.time(); up(f/(n-1),f/shots.FPS); bpy.context.view_layer.update()
    M=np.array(cam.matrix_world); json.dump({'M':M.tolist(),'lens':cam.data.lens,'t':f/(n-1),'T':f/shots.FPS},open(p+'.json','w'))
    sc.render.filepath=p+'.tmp.exr'; bpy.ops.render.render(write_still=True); os.replace(p+'.tmp.exr',p+'.exr'); print('FRAME',a.shot,f,round(time.time()-t,1),flush=True)
