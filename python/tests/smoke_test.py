"""Deterministic release checks, no face model/camera needed. --gui adds Tk smoke test."""
import sys, tempfile
from pathlib import Path
import numpy as np
import cv2
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'tools'),str(ROOT/'src')]
from uv_makeup_editor import LayerCanvas, FacePainter, StudioUI
from texture_warp import warp_texture, prepare_texture
from material import sphere_preview
from region_fill import fill, resize_region

def main():
    # Simple synthetic UV mesh (not a real face); extra vertices enable GUI region initialization.
    uvs=np.random.default_rng(42).uniform(.25,.75,(468,2)).astype(np.float32)
    uvs[:4]=[[.1,.1],[.9,.1],[.9,.9],[.1,.9]]
    faces=np.array([[0,1,2],[0,2,3]],np.int32)
    c=LayerCanvas(64,uvs,faces); c.params=(5,1.,1.,(10,20,210))
    c.mouse(cv2.EVENT_LBUTTONDOWN,32,32,1,None); c.mouse(cv2.EVENT_LBUTTONUP,32,32,0,None)
    assert c.image[32,32,3]==255
    original=c.image.copy(); c.edit_layer('add'); c.params=(5,1.,1.,(220,50,10)); c.brush_material[:]=[20,0,230]
    mask=np.zeros((64,64),np.uint8); mask[26:39,26:39]=255
    assert fill(c,mask,0); assert c.material_map[32,32,0]==20
    assert np.array_equal(c.layers[0].color,original)
    c.edit_layer('opacity',.5); merged,mat=c.merged(); assert 105<=merged[32,32,0]<=120 and merged[32,32,3]==255
    c.edit_layer('visibility'); assert np.array_equal(c.merged()[0],original); c.undo(); assert c.layers[1].visible
    c.edit_layer('lock'); assert not c.editable(); c.undo(); assert c.editable()
    with tempfile.TemporaryDirectory() as t:
        path=Path(t)/'test.npz'; c.save_project(path); d=LayerCanvas(64,uvs,faces); d.load(path); assert len(d.layers)==2; assert np.array_equal(c.merged()[0],d.merged()[0]); assert np.array_equal(c.merged()[1],d.merged()[1]);
    allowed=np.full_like(mask,255); allowed[32,32]=0; assert resize_region(mask,allowed,4)[32,32]==0; assert np.count_nonzero(resize_region(mask,allowed,-3))<np.count_nonzero(mask)
    assert fill(c,mask,0,erase=True); assert c.image[32,32,3]==0; c.undo(); assert c.image[32,32,3]==255
    # Actual render backends with material shading; avoid landmark holes for synthetic data.
    vs=np.column_stack([uvs[:,0],1-uvs[:,1],np.zeros(len(uvs))]).astype(np.float32)
    frame=np.full((96,128,3),140,np.uint8); color,material=c.merged(); prep=prepare_texture(color); pm=material.astype(np.float32)/255*prep[:,:,3:4]
    opts=dict(prepared_texture=prep,prepared_material=pm,return_pick=True,protect_openings=False,lighting_strength=.7,material=dict(roughness=.45,metallic=0.,specular=.5,azimuth=-25.,strength=1.))
    a=warp_texture(frame,vs,faces,uvs,color,backend='numpy',fast_shader=False,**opts)
    b=warp_texture(frame,vs,faces,uvs,color,backend='numba',fast_shader=True,**opts)
    assert np.abs(a[0].astype(int)-b[0].astype(int)).max()<=1
    assert np.array_equal(a[2],b[2]); assert np.allclose(a[3]['x'],b[3]['x'],atol=1e-4); assert np.allclose(a[3]['y'],b[3]['y'],atol=1e-4)
    painter=FacePainter(c); painter.pick=b[3]; painter.width=128; uv=painter.lookup(64,48); assert uv is not None; painter.mirror=True; assert painter.lookup(63,48)==uv
    blank=np.zeros_like(color); out=warp_texture(frame,vs,faces,uvs,blank,backend='numba',protect_openings=False,return_pick=True,material=opts['material']); assert np.array_equal(frame,out[0])
    assert sphere_preview((55,35,190),opts['material']).shape==(180,180,3)
    if '--gui' in sys.argv:
        ui=StudioUI(c,painter,SimpleNamespace(display_scale=2)); ui.root.update(); ui.update_uv(); ui.show(ui.live,b[0]); ui.root.update(); assert not {'smoothing','backend','fast_shader'} & ui.buttons.keys(); assert {'layer_add','bucket','freeze','native_preview'}<=ui.buttons.keys(); key=ui.uv_display_key; image=ui.uv.image; ui.update_uv(); assert ui.uv_display_key==key and ui.uv.image is image; ui.root.destroy(); print('Tk GUI smoke: PASS')
    print('Layer/history/save, region, shader/backend, picking, sphere: PASS')
if __name__=='__main__': main()
