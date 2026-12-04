// Linear-light pigment shading; approximate artistic BRDF, not calibrated optics.
export const linear=x=>x<=.04045?x/12.92:((x+.055)/1.055)**2.4;
export const srgb=x=>{x=Math.max(0,Math.min(1,x));return x<=.0031308?12.92*x:1.055*x**(1/2.4)-.055;};
export const LUT=Float32Array.from({length:256},(_,i)=>linear(i/255));
// Interpolated lookup tables: linear input uses byte-scale coordinates.
const SRGB_TABLE=Float32Array.from({length:4097},(_,i)=>255*srgb(i/4096));
export function fastLinearByte(x){x=Math.max(0,Math.min(255,x));const i=Math.floor(x),f=x-i;return LUT[i]+(LUT[Math.min(255,i+1)]-LUT[i])*f;}
export function fastSrgbByte(x){x=Math.max(0,Math.min(1,x))*4096;const i=Math.floor(x),f=x-i;return SRGB_TABLE[i]+(SRGB_TABLE[Math.min(4096,i+1)]-SRGB_TABLE[i])*f;}
export function prepareMaterial(p){const a=p.angle*Math.PI/180,lx=Math.sin(a)*.65,ly=.45,lz=Math.sqrt(1-lx*lx-ly*ly),hl=Math.hypot(lx,ly,lz+1);return {...p,lx,ly,lz,hx:lx/hl,hy:ly/hl,hz:(lz+1)/hl,power:2+126*(1-p.roughness)**2,fres:(1-(lz+1)/hl)**5};}
export function shadePrepared(out,r,g,b,nx,ny,nz,p,gain=1){
 const len=Math.sqrt(nx*nx+ny*ny+nz*nz)||1; nx/=len;ny/=len;nz/=len;
 const nl=Math.max(0,nx*p.lx+ny*p.ly+nz*p.lz),nh=Math.max(0,nx*p.hx+ny*p.hy+nz*p.hz);
 const spec=p.specular*nh**p.power*nl, diffuse=(.62+.38*nl)*(1-.65*p.metallic);
 for(let k=0;k<3;k++){const c=Math.min(1,(k===0?r:k===1?g:b)*gain),f0=.04*(1-p.metallic)+c*p.metallic,F=f0+(1-f0)*p.fres;const lit=c*diffuse+F*spec*2;out[k]=fastSrgbByte(c+(lit-c)*p.strength);}
}
export function shade(out,r,g,b,nx,ny,nz,p,gain=1){shadePrepared(out,r,g,b,nx,ny,nz,prepareMaterial(p),gain);}
export function sphere(ctx,p,rgb){const w=ctx.canvas.width,h=ctx.canvas.height,im=ctx.createImageData(w,h),out=new Float32Array(3),rad=Math.min(w,h)*.43,prepared=prepareMaterial(p);for(let y=0;y<h;y++)for(let x=0;x<w;x++){const nx=(x-w/2)/rad,ny=(h/2-y)/rad,d=nx*nx+ny*ny,i=(y*w+x)*4;if(d<=1){shadePrepared(out,LUT[rgb[0]],LUT[rgb[1]],LUT[rgb[2]],nx,ny,Math.sqrt(1-d),prepared);im.data.set(out,i);}else im.data.set([25,32,40],i);im.data[i+3]=255;}ctx.putImageData(im,0,0);}
