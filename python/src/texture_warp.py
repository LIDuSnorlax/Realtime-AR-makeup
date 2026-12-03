"""CPU screen-space face rasterizer. OBJ UVs remain unchanged."""
import cv2
import numpy as np
from material import vertex_normals, shade, linear as to_linear, srgb as to_srgb

# Ordered closed contours (last point joins first).
RIGHT_EYE = [33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246]
LEFT_EYE = [263,249,390,373,374,380,381,382,362,398,384,385,386,387,388,466]
INNER_LIP = [78,191,80,81,82,13,312,311,310,415,308,324,318,402,317,14,87,178,88,95]


def opening_mask(screen, shape, feather=1.0):
    """ROI-local screen coordinates; 1 means preserve camera pixels."""
    mask = np.zeros(shape, np.uint8)
    for ids, ends, gap in [(RIGHT_EYE,(33,133),(159,145)),
                           (LEFT_EYE,(263,362),(386,374)),
                           (INNER_LIP,(78,308),(13,14))]:
        if len(screen) <= max(ids):
            continue
        width = np.linalg.norm(screen[ends[0]]-screen[ends[1]])
        height = np.linalg.norm(screen[gap[0]]-screen[gap[1]])
        poly = screen[ids].astype(np.float32)
        # Avoid cutting a conspicuous line across closed eyes/lips.
        if height < max(1.0, 0.035*width) or abs(cv2.contourArea(poly)) < 2:
            continue
        cv2.fillPoly(mask, [np.rint(poly*16).astype(np.int32)], 255, shift=4)
    soft = mask.astype(np.float32)/255.0
    if feather > 0:
        soft = cv2.GaussianBlur(soft, (0,0), feather)
        # Keep interior fully protected; feather only outward.
        soft = np.maximum(soft, mask.astype(np.float32)/255.0)
    return soft


def prepare_texture(texture):
    """Premultiply alpha before bilinear filtering to avoid dark PNG fringes."""
    if texture is None or texture.dtype != np.uint8:
        raise ValueError('Expected an 8-bit PNG or JPEG texture')
    if texture.ndim == 2:
        texture = cv2.cvtColor(texture, cv2.COLOR_GRAY2BGR)
    if texture.ndim != 3 or texture.shape[2] not in (3,4):
        raise ValueError('Expected BGR or BGRA texture')
    t = texture.astype(np.float32)/255.0
    if t.shape[2] == 3:
        t = np.concatenate((t, np.ones(t.shape[:2]+(1,), np.float32)), axis=2)
    t[:,:,:3] *= t[:,:,3:4]
    return t


_levels = np.arange(256, dtype=np.float32)/255.0
_LINEAR_LUT = np.where(_levels <= .04045, _levels/12.92, ((_levels+.055)/1.055)**2.4)

def lighting_gain(roi, covered, openings, strength, face_width):
    """Approximate relative illumination from camera luma, not intrinsic albedo.
    Masked low-pass avoids mixing background/eye/mouth colors into shading.
    Retain a limited local detail component to preserve skin texture.
    """
    # Camera values originate from uint8; lookup avoids per-frame gamma powers.
    linear = _LINEAR_LUT[roi] if roi.dtype == np.uint8 else to_linear(roi / 255.0)
    lum = linear @ np.array([.0722, .7152, .2126], np.float32)
    weight = covered.astype(np.float32) * (1-openings)
    valid = weight > .95
    if not valid.any():
        return np.ones(lum.shape, np.float32)
    sigma = max(2., face_width * .025)
    den = cv2.GaussianBlur(weight, (0,0), sigma)
    num = cv2.GaussianBlur(lum * weight, (0,0), sigma)
    ref = max(float(np.median(lum[valid])), .035)
    smooth = np.divide(num, den, out=np.full_like(lum, ref), where=den>1e-4)
    broad = np.clip((smooth + .015)/(ref + .015), .35, 2.2)
    detail = np.clip((lum + .015)/(smooth + .015), .5, 1.65)
    gain = np.clip(broad ** .65 * detail ** .35, .3, 2.4)
    return (gain ** np.clip(strength,0,1)).astype(np.float32)


def shade_and_blend(roi, sampled, factor, covered, openings, strength, face_width):
    alpha = sampled[:,:,3:4]*factor[:,:,None]
    # Keep the original sRGB blend exactly when lighting is disabled.
    if strength <= 0:
        return roi*(1-alpha)+255*sampled[:,:,:3]*factor[:,:,None]
    pigment = np.divide(sampled[:,:,:3], sampled[:,:,3:4],
                        out=np.zeros_like(sampled[:,:,:3]), where=sampled[:,:,3:4]>1e-6)
    def linear(x):
        return np.where(x<=.04045,x/12.92,((x+.055)/1.055)**2.4)
    gain = lighting_gain(roi,covered,openings,strength,face_width)
    shaded = np.clip(linear(pigment)*gain[:,:,None],0,1)
    # Convert shaded pigment back to sRGB before compositing, so the existing
    # opacity behavior stays consistent with the original editor.
    shaded = np.where(shaded<=.0031308,12.92*shaded,1.055*shaded**(1/2.4)-.055)
    return roi*(1-alpha)+255*shaded*alpha


def warp_texture(frame, vertices, faces, uvs, texture, opacity=0.75,
                 *, depth_test=True, protect_openings=True, feather=1.0,
                 prepared_texture=None, return_debug=False, return_pick=False, lighting_strength=0.0, backend="numpy", preview_only=False, material=None, prepared_material=None, fast_shader=True):
    """preview_only skips unused full-frame warped/coverage outputs (None).
    Legacy return: result, warped BGR, geometric coverage (uint8).
    With return_debug=True, append dict containing depth and opening mask.
    Smaller MediaPipe z is nearer; affine screen-space depth interpolation.
    """
    h,w = frame.shape[:2]
    tex = prepare_texture(texture) if prepared_texture is None else prepared_texture
    th,tw = tex.shape[:2]
    screen = np.asarray(vertices[:,:2], np.float32)*np.array([w,h],np.float32)
    z = np.asarray(vertices[:,2], np.float32)
    uv = np.asarray(uvs, np.float32).copy()
    uv[:,0] *= tw-1
    uv[:,1] = (1-uv[:,1])*(th-1)
    if not np.isfinite(screen).all() or not np.isfinite(z).all():
        raise ValueError('Non-finite landmark coordinates')
    # Restrict work to face ROI, with room for mask feathering.
    pad = int(np.ceil(4*max(feather,0)))+2
    x0 = int(np.clip(np.floor(screen[:,0].min())-pad,0,w))
    y0 = int(np.clip(np.floor(screen[:,1].min())-pad,0,h))
    x1 = int(np.clip(np.ceil(screen[:,0].max())+pad+1,0,w))
    y1 = int(np.clip(np.ceil(screen[:,1].max())+pad+1,0,h))
    result = frame.copy()
    if backend not in ("numpy", "numba"): raise ValueError("Unknown raster backend")
    warped_full = None if preview_only else np.zeros_like(frame)
    coverage_full = None if preview_only else np.zeros((h,w),np.uint8)
    if x1<=x0 or y1<=y0:
        out = (result,warped_full,coverage_full)
        if return_debug:
            out += ({'depth':np.full((h,w),np.inf,np.float32),'openings':np.zeros((h,w),np.uint8)},)
        if return_pick:
            out += ({'origin': (x0,y0), 'x': np.empty((0,0),np.float32), 'y': np.empty((0,0),np.float32)},)
        return out
    p = screen-np.array([x0,y0],np.float32)
    rh,rw = y1-y0,x1-x0
    raster = rasterize_numba if backend == 'numba' else rasterize_numpy
    normals = vertex_normals(vertices,faces,w,h) if material is not None else None
    normal_map = np.zeros((rh,rw,3),np.float32) if normals is not None else None
    mx,my,depth = raster(p,z,uv,faces,rh,rw,depth_test,normals,normal_map)
    covered = np.isfinite(depth)
    sampled = cv2.remap(tex,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    openings = opening_mask(p,(rh,rw),feather) if protect_openings else np.zeros((rh,rw),np.float32)
    factor = covered.astype(np.float32)*(1-openings)*np.clip(opacity,0,1)
    camera_roi = frame[y0:y1,x0:x1]
    roi = camera_roi.astype(np.float32)
    if material is None:
        blended = shade_and_blend(roi, sampled, factor, covered, openings,
                                  lighting_strength, max(1., float(np.ptp(screen[:,0]))))
    if material is not None:
        alpha=sampled[:,:,3:4]*factor[:,:,None]
        active=alpha[:,:,0]>0
        count=np.count_nonzero(active)
        if fast_shader and count==0:
            blended=roi
        elif fast_shader and count<active.size*.60:
            # Only shade pixels contributing to the final image; retain full-face
            # lighting estimation and original picking/depth/coverage buffers.
            sa=sampled[active].reshape(-1,1,4)
            pigment=np.divide(sa[:,:,:3],sa[:,:,3:4],out=np.zeros_like(sa[:,:,:3]),where=sa[:,:,3:4]>1e-6)
            base=to_linear(pigment)
            if lighting_strength>0:
                gain=lighting_gain(camera_roi,covered,openings,lighting_strength,max(1.,float(np.ptp(screen[:,0]))))
                base=np.clip(base*gain[active].reshape(-1,1,1),0,1)
            params=dict(material)
            if prepared_material is not None:
                if prepared_material.shape != tex.shape[:2]+(3,):
                    raise ValueError("Material map shape mismatch")
                ms=cv2.remap(prepared_material,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)[active].reshape(-1,1,3)
                ms=np.divide(ms,sa[:,:,3:4],out=np.zeros_like(ms),where=sa[:,:,3:4]>1e-6)
                params.update(roughness=ms[:,:,0],metallic=ms[:,:,1],specular=ms[:,:,2])
            shaded=to_srgb(shade(base,normal_map[active].reshape(-1,1,3),**params)).reshape(-1,3)
            blended=roi.copy()
            blended[active]=roi[active]*(1-alpha[active])+255*shaded*alpha[active]
        else:
            pigment=np.divide(sampled[:,:,:3],sampled[:,:,3:4],out=np.zeros_like(sampled[:,:,:3]),where=sampled[:,:,3:4]>1e-6)
            base=to_linear(pigment)
            if lighting_strength>0:
                base=np.clip(base*lighting_gain(camera_roi if fast_shader else roi,covered,openings,lighting_strength,max(1.,float(np.ptp(screen[:,0]))))[:,:,None],0,1)
            params=dict(material)
            if prepared_material is not None:
                if prepared_material.shape != tex.shape[:2]+(3,):
                    raise ValueError("Material map shape mismatch")
                ms=cv2.remap(prepared_material,mx,my,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
                ms=np.divide(ms,sampled[:,:,3:4],out=np.zeros_like(ms),where=sampled[:,:,3:4]>1e-6)
                params.update(roughness=ms[:,:,0],metallic=ms[:,:,1],specular=ms[:,:,2])
            shaded=to_srgb(shade(base,normal_map,**params))
            blended=roi*(1-alpha)+255*shaded*alpha
    result[y0:y1,x0:x1] = np.clip(np.rint(blended),0,255).astype(np.uint8)
    if not preview_only:
        straight = np.divide(sampled[:,:,:3],sampled[:,:,3:4],out=np.zeros_like(sampled[:,:,:3]),where=sampled[:,:,3:4]>1e-6)
        warped_full[y0:y1,x0:x1] = np.clip(straight*covered[:,:,None]*255,0,255).astype(np.uint8)
        coverage_full[y0:y1,x0:x1] = covered.astype(np.uint8)*255
    out = (result,warped_full,coverage_full)
    if return_debug:
        df = np.full((h,w),np.inf,np.float32); df[y0:y1,x0:x1]=depth
        mf = np.zeros((h,w),np.uint8); mf[y0:y1,x0:x1]=np.rint(openings*255).astype(np.uint8)
        out += ({'depth':df,'openings':mf},)
    if return_pick:
        valid = covered & (openings < 0.5)
        mx[~valid] = -1
        my[~valid] = -1
        out += ({'origin': (x0,y0), 'x': mx, 'y': my},)
    return out


def rasterize_numpy(p,z,uv,faces,rh,rw,depth_test,normals=None,normal_map=None):
    mx = np.full((rh,rw),-1,np.float32)
    my = np.full((rh,rw),-1,np.float32)
    depth = np.full((rh,rw),np.inf,np.float32)
    for ids in faces:
        a,b,c = p[ids]
        e1,e2 = b-a,c-a
        det = float(e1[0]*e2[1]-e1[1]*e2[0])
        if abs(det)<1e-4:
            continue
        lo = np.maximum(np.floor(np.minimum(np.minimum(a,b),c)).astype(int),0)
        hi = np.minimum(np.ceil(np.maximum(np.maximum(a,b),c)).astype(int)+1,[rw,rh])
        lx,ly = lo; rx,ry = hi
        if rx<=lx or ry<=ly:
            continue
        # Broadcast integer pixel centers without allocating full grids.
        dx = np.arange(lx,rx,dtype=np.float32)[None,:]-a[0]
        dy = np.arange(ly,ry,dtype=np.float32)[:,None]-a[1]
        l1 = (dx*e2[1]-dy*e2[0])/det
        l2 = (e1[0]*dy-e1[1]*dx)/det
        l0 = 1-l1-l2
        inside = (l0>=-1e-5)&(l1>=-1e-5)&(l2>=-1e-5)
        zz = z[ids]
        zp = zz[0]+l1*(zz[1]-zz[0])+l2*(zz[2]-zz[0])
        d = depth[ly:ry,lx:rx]
        valid = inside & (zp<d) if depth_test else inside
        if not valid.any():
            continue
        t = uv[ids]
        u = t[0,0]+l1*(t[1,0]-t[0,0])+l2*(t[2,0]-t[0,0])
        v = t[0,1]+l1*(t[1,1]-t[0,1])+l2*(t[2,1]-t[0,1])
        d[valid] = zp[valid]
        mx[ly:ry,lx:rx][valid] = u[valid]
        my[ly:ry,lx:rx][valid] = v[valid]
        if normals is not None:
            nn=normals[ids]
            interp=nn[0]+l1[:,:,None]*(nn[1]-nn[0])+l2[:,:,None]*(nn[2]-nn[0])
            normal_map[ly:ry,lx:rx][valid]=interp[valid]
    return mx,my,depth


try:
    from numba import njit
except ImportError:
    njit = None


def _rasterize_scalar(p,z,uv,faces,rh,rw,depth_test,normals=None,normal_map=None):
    mx=np.full((rh,rw),-1,np.float32)
    my=np.full((rh,rw),-1,np.float32)
    depth=np.full((rh,rw),np.inf,np.float32)
    one=np.float32(1.)
    for tri in faces:
        i,j,k=tri[0],tri[1],tri[2]
        ax,ay=p[i,0],p[i,1]
        bx,by=p[j,0],p[j,1]
        cx,cy=p[k,0],p[k,1]
        ex,ey=bx-ax,by-ay
        fx,fy=cx-ax,cy-ay
        det=ex*fy-ey*fx
        if abs(det)<1e-4: continue
        lx=max(0,int(np.floor(min(ax,bx,cx))))
        ly=max(0,int(np.floor(min(ay,by,cy))))
        rx=min(rw,int(np.ceil(max(ax,bx,cx)))+1)
        ry=min(rh,int(np.ceil(max(ay,by,cy)))+1)
        for y in range(ly,ry):
            dy=np.float32(y)-ay
            for x in range(lx,rx):
                dx=np.float32(x)-ax
                l1=(dx*fy-dy*fx)/det
                l2=(ex*dy-ey*dx)/det
                l0=one-l1-l2
                if l0 < -1e-5 or l1 < -1e-5 or l2 < -1e-5: continue
                zp=z[i]+l1*(z[j]-z[i])+l2*(z[k]-z[i])
                if depth_test and not zp<depth[y,x]: continue
                depth[y,x]=zp
                mx[y,x]=uv[i,0]+l1*(uv[j,0]-uv[i,0])+l2*(uv[k,0]-uv[i,0])
                my[y,x]=uv[i,1]+l1*(uv[j,1]-uv[i,1])+l2*(uv[k,1]-uv[i,1])
                if normals is not None and normal_map is not None:
                    for c in range(3):
                        normal_map[y,x,c]=normals[i,c]+l1*(normals[j,c]-normals[i,c])+l2*(normals[k,c]-normals[i,c])
    return mx,my,depth

if njit is not None:
    rasterize_numba=njit(cache=True,fastmath=False)(_rasterize_scalar)
else:
    def rasterize_numba(*args):
        raise RuntimeError('Install numba, or use --backend numpy')
