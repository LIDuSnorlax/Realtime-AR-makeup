// Independent RGBA and RMS maps. Stroke history stores both maps.
export class Painter {
 constructor(w,h){this.w=w;this.h=h;this.data=new Uint8ClampedArray(w*h*4);this.material=new Uint8ClampedArray(w*h*3);this.coverage=new Float32Array(w*h);this.undo=[];this.redo=[];this.before=null;}
 snapshot(){return {color:this.data.slice(),material:this.material.slice()};}
 restore(s){this.data.set(s.color);this.material.set(s.material);}
 push(stack,s){stack.push(s);if(stack.length>20)stack.shift();}
 remember(){this.push(this.undo,this.snapshot());this.redo=[];}
 replace(data,material=[.45,0,.5]){this.end();this.remember();this.data.set(data);for(let k=0;k<this.w*this.h;k++)for(let c=0;c<3;c++)this.material[k*3+c]=this.data[k*4+3]?255*material[c]:0;}
 clear(){this.replace(new Uint8ClampedArray(this.data.length));}
 history(redo=false){this.end();const from=redo?this.redo:this.undo,to=redo?this.undo:this.redo;if(!from.length)return false;this.push(to,this.snapshot());this.restore(from.pop());return true;}
 begin(params){this.end();this.before=this.snapshot();this.coverage.fill(0);this.params=params;this.changed=false;}
 end(){if(this.before&&this.changed){this.push(this.undo,this.before);this.redo=[];}this.before=null;}
 dab(x,y){if(!this.before)return;const {radius,opacity,hardness,color,erase,material=[.45,0,.5]}=this.params;for(let j=Math.max(0,Math.floor(y-radius));j<=Math.min(this.h-1,Math.ceil(y+radius));j++)for(let i=Math.max(0,Math.floor(x-radius));i<=Math.min(this.w-1,Math.ceil(x+radius));i++){const d=Math.hypot(i-x,j-y)/radius;if(d>=1)continue;const a=opacity*Math.min(1,(1-d)/Math.max(.02,1-hardness)),k=j*this.w+i;if(this.allowed&&!this.allowed[k]||a<=this.coverage[k])continue;this.coverage[k]=a;const t=k*4,m=k*3,old=this.before.color[t+3]/255,out=erase?old*(1-a):a+old*(1-a);this.data[t+3]=255*out;for(let c=0;c<3;c++){this.data[t+c]=out<=0?0:erase?this.before.color[t+c]:(color[c]*a+this.before.color[t+c]*old*(1-a))/out;this.material[m+c]=this.data[t+3]===0?0:erase?this.before.material[m+c]:(255*material[c]*a+this.before.material[m+c]*old*(1-a))/out;}this.changed=true;}}
 line(a,b){const d=Math.hypot(b[0]-a[0],b[1]-a[1]),steps=Math.max(1,Math.ceil(d/Math.max(1,this.params.radius*.25)));for(let i=1;i<=steps;i++)this.dab(a[0]+(b[0]-a[0])*i/steps,a[1]+(b[1]-a[1])*i/steps);}
}
