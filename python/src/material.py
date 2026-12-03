"""Shared approximate material shader for face and sphere; BGR linear-light math."""
import numpy as np
import cv2


def linear(c):
    c=np.clip(c,0,1)
    return np.where(c<=.04045,c/12.92,((c+.055)/1.055)**2.4)


def srgb(c):
    c=np.clip(c,0,1)
    return np.where(c<=.0031308,12.92*c,1.055*c**(1/2.4)-.055)


def normalize(a):
    return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-8)


def vertex_normals(vertices,faces,w,h):
    # Weak-perspective camera-facing coordinate system: x right, y up, z forward.
    p=np.asarray(vertices,np.float32)*np.array([w,-h,-w],np.float32)
    tri=p[faces]
    cross=np.cross(tri[:,1]-tri[:,0],tri[:,2]-tri[:,0])
    # Consistent global winding; do not flip individual triangles.
    if cross[:,2].sum()<0: cross=-cross
    n=np.zeros_like(p)
    for k in range(3): np.add.at(n,faces[:,k],cross)
    return normalize(n).astype(np.float32)


def shade(base,normals,roughness=.45,metallic=0.,specular=.5,azimuth=-25.,strength=1.):
    """Stylized Blinn-Phong direct lighting, not calibrated cosmetic BRDF.
    Base is linear BGR, normals camera-facing. Shared by sphere and face.
    """
    n=normalize(normals)
    angle=np.deg2rad(azimuth)
    l=normalize(np.array([np.sin(angle)*.85,.5,np.cos(angle)*.85],np.float32))
    v=np.array([0,0,1],np.float32); half=normalize(l+v)
    nl=np.clip(n@l,0,1); nv=np.clip(n[:,:,2],0,1); nh=np.clip(n@half,0,1)
    r=np.clip(roughness,.08,1); m=np.clip(metallic,0,1); s=np.clip(specular,0,1)
    # Bounded normalized highlight lobe, with Fresnel tint for metallic pigment.
    exponent=2+126*(1-r)**2
    mc=np.asarray(m)[...,None]
    f0=.04*(1-mc)+base*mc
    fresnel=f0+(1-f0)*(1-float(v@half))**5
    highlight=(nh**exponent)*nl*(nv>0)*s*(1.2-.65*r)
    diffuse=base*(.72+.28*nl[:,:,None])*(1-.65*mc)
    lit=diffuse+fresnel*highlight[:,:,None]*3
    return np.clip(base+(lit-base)*np.clip(strength,0,1),0,1)


def sphere_preview(color,params,size=180,enabled=True):
    yy,xx=np.mgrid[:size,:size].astype(np.float32)
    x=(xx-(size-1)/2)/(size*.43); y=((size-1)/2-yy)/(size*.43)
    mask=x*x+y*y<=1
    n=np.stack([x,y,np.sqrt(np.maximum(0,1-x*x-y*y))],axis=-1)
    base=np.broadcast_to(linear(np.array(color,np.float32)/255),(size,size,3))
    lit=shade(base,n,**params) if enabled else base
    out=np.full((size,size,3),35,np.uint8)
    out[mask]=np.rint(srgb(lit[mask])*255).astype(np.uint8)
    return out
