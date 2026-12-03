"""Compare identical inputs; excludes camera, GUI and JIT warm-up."""
import argparse, sys, time
from pathlib import Path
import numpy as np
import cv2
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from texture_warp import warp_texture, prepare_texture

def main():
    p=argparse.ArgumentParser(); p.add_argument('--synthetic',action='store_true'); p.add_argument('--repeat',type=int,default=30); args=p.parse_args()
    if args.repeat<1: raise ValueError('repeat must be positive')
    if args.synthetic:
        # 22 x 22 grid, 882 triangles; deterministic synthetic workload.
        yy,xx=np.mgrid[0:22,0:22]; uv=np.stack([xx.ravel()/21,1-yy.ravel()/21],1).astype(np.float32)
        vertices=np.column_stack([.25+uv[:,0]*.5,.2+(1-uv[:,1])*.6,.1*(uv[:,0]-.5)**2]).astype(np.float32)
        faces=np.array([(a,b,c) for y in range(21) for x in range(21) for a,b,c in [(y*22+x,y*22+x+1,(y+1)*22+x), (y*22+x+1,(y+1)*22+x+1,(y+1)*22+x)]],np.int32)
        frame=np.full((480,640,3),150,np.uint8)
    else:
        with np.load(ROOT/'assets/tracked_face.npz') as d:
            vertices,faces,uv=[d[k] for k in ('vertices','faces','uvs')]
        frame=cv2.imread(str(ROOT/'assets/tracked_frame.png'))
        if frame is None: raise FileNotFoundError('Save a frame with track_face.py (S) first')
    tex=np.random.default_rng(42).integers(0,256,(640,640,4),dtype=np.uint8); prepared=prepare_texture(tex)
    for light in (0.,.7):
        outputs={}; times={}
        for backend in ('numpy','numba'):
            def run(): return warp_texture(frame,vertices,faces,uv,tex,prepared_texture=prepared,return_pick=True,return_debug=True,lighting_strength=light,backend=backend)
            outputs[backend]=run(); run(); samples=[]
            for _ in range(args.repeat):
                t=time.perf_counter(); run(); samples.append((time.perf_counter()-t)*1000)
            times[backend]=np.median(samples); print(f'Light {light:.1f} {backend}: median {times[backend]:.2f} ms, p95 {np.percentile(samples,95):.2f} ms')
        a,b=outputs.values(); diff=np.abs(a[0].astype(np.int16)-b[0].astype(np.int16)); print(f'Speedup {times["numpy"]/times["numba"]:.2f}x | RGB MAE {diff.mean():.6f} | max {diff.max()} | coverage mismatch {np.count_nonzero(a[2]!=b[2])}')
        for axis in ('x','y'):
            x,y=a[4][axis],b[4][axis]; valid=(x>=0)&(y>=0); print(f'Pick {axis}: validity mismatch {np.count_nonzero((x>=0)!=(y>=0))}, max shared error {np.max(np.abs(x[valid]-y[valid])) if valid.any() else 0:.6f} px')
if __name__=='__main__': main()
