"""Layer storage and alpha-weighted texture compositing (bottom to top)."""
from dataclasses import dataclass
import numpy as np

@dataclass
class Layer:
    name: str
    color: np.ndarray
    material: np.ndarray
    opacity: float = 1.
    visible: bool = True
    locked: bool = False

    def clone(self):
        return Layer(self.name,self.color.copy(),self.material.copy(),self.opacity,self.visible,self.locked)


def composite(layers):
    active=[l for l in layers if l.visible and l.opacity>0]
    if len(active)==1 and active[0].opacity==1:
        return active[0].color.copy(),active[0].material.copy()
    h,w=layers[0].color.shape[:2]
    a=np.zeros((h,w,1),np.float32)
    c=np.zeros((h,w,3),np.float32); m=np.zeros_like(c)
    for l in active:
        b=l.color[:,:,3:4].astype(np.float32)*(l.opacity/255)
        c=l.color[:,:,:3]*b+c*(1-b)
        m=l.material*b+m*(1-b)
        a=b+a*(1-b)
    c=np.divide(c,a,out=c,where=a>1e-8); m=np.divide(m,a,out=m,where=a>1e-8)
    return (np.clip(np.rint(np.concatenate((c,a*255),axis=2)),0,255).astype(np.uint8),np.clip(np.rint(m),0,255).astype(np.uint8))
