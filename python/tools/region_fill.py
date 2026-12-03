"""Canonical UV semantic masks and source-over material fill."""
import cv2
import numpy as np

UPPER=[61,185,40,39,37,0,267,269,270,409,291,308,415,310,311,312,13,82,81,80,191,78]
LOWER=[61,146,91,181,84,17,314,405,321,375,291,308,324,318,402,317,14,87,178,88,95,78]
EYES={'Right': [33,7,163,144,145,153,154,155,133,173,157,158,159,160,161,246], 'Left':[263,249,390,373,374,380,381,382,362,398,384,385,386,387,388,466]}
INNER=[78,191,80,81,82,13,312,311,310,415,308,324,318,402,317,14,87,178,88,95]

def build_regions(points,surface):
    def poly(ids):
        m=np.zeros_like(surface); cv2.fillPoly(m,[points[ids].astype(np.int32)],255); return m
    def clip(m): return cv2.bitwise_and(m,surface)
    holes=poly(INNER)
    for ids in EYES.values(): holes=cv2.bitwise_or(holes,poly(ids))
    upper=clip(cv2.bitwise_and(poly(UPPER),cv2.bitwise_not(holes)))
    lower=clip(cv2.bitwise_and(poly(LOWER),cv2.bitwise_not(holes)))
    lower[upper>0]=0
    regions={'Upper lip':upper,'Lower lip':lower,'Both lips':upper|lower}
    rings=[]
    for side,ids in EYES.items():
        eye=poly(ids); width=np.linalg.norm(points[ids[0]]-points[ids[8]])
        r=max(2,round(width*.20)); kernel=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*r+1,2*r+1))
        ring=clip(cv2.dilate(eye,kernel)&cv2.bitwise_not(holes)); regions[side+' eye ring']=ring; rings.append(ring)
    regions['Both eye rings']=rings[0]|rings[1]
    # Approximate blush zones, centered on stable cheek landmarks.
    cheeks=[]
    for side,center,edge in [('Right',50,234),('Left',280,454)]:
        m=np.zeros_like(surface); scale=max(4,round(np.linalg.norm(points[center]-points[edge])*.65));
        cv2.ellipse(m,tuple(points[center]),(scale,max(3,round(scale*.65))),0,0,360,255,-1)
        m=clip(m & cv2.bitwise_not(holes | upper | lower | rings[0] | rings[1])); regions[side+' cheek']=m; cheeks.append(m)
    regions['Both cheeks']=cheeks[0]|cheeks[1]
    return regions

def protected_surface(points, surface):
    holes = np.zeros_like(surface)
    for ids in [INNER, *EYES.values()]:
        cv2.fillPoly(holes, [points[ids].astype(np.int32)], 255)
    return surface & cv2.bitwise_not(holes)


def resize_region(mask, allowed, pixels):
    """Signed UV-pixel offset, clipped to the face and protected openings."""
    pixels = int(pixels)
    if pixels:
        r = abs(pixels)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*r+1, 2*r+1))
        op = cv2.dilate if pixels > 0 else cv2.erode
        mask = op(mask, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=0)
    return mask & allowed


def paired_region(name):
    if name.startswith(('Left ', 'Right ')):
        suffix = name.split(' ', 1)[1]
        return {'eye ring':'Both eye rings', 'cheek':'Both cheeks'}.get(suffix, name)
    return name


def fill(canvas,mask,feather,erase=False):
    canvas.finish()
    if not np.any(mask): return False
    radius,opacity,hardness,color=canvas.params
    if opacity<=0: return False
    a=mask.astype(np.float32)/255
    if feather>0:
        d=cv2.distanceTransform((mask>0).astype(np.uint8),cv2.DIST_L2,5)
        a*=np.clip(d/feather,0,1)
    a*=opacity
    valid=a>0
    if not valid.any(): return False
    canvas.remember()
    old=canvas.image[valid].astype(np.float32)/255
    oa=old[:,3:4]; b=a[valid,None]; out=b+oa*(1-b)
    if erase:
        out = oa * (1-b)
        old[:,3:4] = out
        old[out[:,0] <= 0, :3] = 0
        canvas.image[valid] = np.rint(old*255).astype(np.uint8)
        cleared = canvas.image[:,:,3] == 0
        canvas.image[cleared,:3] = 0
        canvas.material_map[cleared] = [115,0,128]
        canvas.dirty = True
        return True
    rgb=(np.asarray(color,np.float32)/255*b+old[:,:3]*oa*(1-b))/np.maximum(out,1e-8)
    mat=(canvas.brush_material.astype(np.float32)*b+canvas.material_map[valid].astype(np.float32)*oa*(1-b))/np.maximum(out,1e-8)
    canvas.image[valid]=np.clip(np.rint(np.concatenate([rgb,out],axis=1)*255),0,255).astype(np.uint8)
    canvas.material_map[valid]=np.clip(np.rint(mat),0,255).astype(np.uint8)
    canvas.dirty=True
    return True
