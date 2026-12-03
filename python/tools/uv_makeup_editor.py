"""Facial Material Studio V10.3: synchronous CPU editor."""
from pathlib import Path
import argparse
import json
import sys
import time
import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from texture_warp import warp_texture, prepare_texture, rasterize_numba
from material import sphere_preview

class Canvas:
    def __init__(self, size, uvs, faces):
        self.size = size
        self.image = np.zeros((size,size,4), np.uint8)
        self.material_map = np.zeros((size,size,3),np.uint8)
        self.material_map[:]=[115,0,128]
        self.brush_material = np.array([115,0,128],np.uint8)
        self.before_material = None
        self.stroke_material = self.brush_material.copy()
        self.map_view = 0
        self.guide = True
        self.eraser = False
        self.undo_stack = []
        self.redo_stack = []
        self.before = None
        self.mask = np.zeros((size,size), np.uint8)
        self.last = None
        self.dirty = True
        self.cursor = None
        self.points = np.rint(uvs * [size-1, -(size-1)] + [0,size-1]).astype(np.int32)
        self.faces = faces
        self.surface = np.zeros((size,size),np.uint8)
        for tri in faces:
            cv2.fillConvexPoly(self.surface,self.points[tri],255)
        yy,xx = np.indices((size,size))
        checker = np.where((xx//20+yy//20)%2, 180, 220).astype(np.uint8)
        self.background = np.repeat(checker[:,:,None],3,axis=2)
        self.lines = np.zeros((size,size),np.uint8)
        for tri in faces:
            cv2.polylines(self.lines,[self.points[tri]],True,255,1,cv2.LINE_AA)
        self.params = (20, .8, .65, (55,35,190))
        self._preview_cache = None
        self._preview_key = None
        self.revision = 0

    def clear(self):
        self.finish(); self.remember(); self.image.fill(0); self.material_map[:]=[115,0,128]; self.dirty = True

    def load(self, path):
        if path.suffix.lower()==".npz":
            with np.load(path,allow_pickle=False) as d:
                image=d["color"]; mat=d["material"]
            if image.shape!=self.image.shape or mat.shape!=self.material_map.shape or image.dtype!=np.uint8 or mat.dtype!=np.uint8:
                raise ValueError("Project size/type mismatch; launch with matching --size")
            self.finish(); self.remember(); self.image=image.copy(); self.material_map=mat.copy(); self.dirty=True
            return
        raw = cv2.imdecode(np.fromfile(path,np.uint8),cv2.IMREAD_UNCHANGED)
        if raw is None or raw.dtype != np.uint8:
            raise ValueError('Cannot read 8-bit image')
        if raw.ndim == 2: raw = cv2.cvtColor(raw,cv2.COLOR_GRAY2BGRA)
        elif raw.shape[2] == 3: raw = cv2.cvtColor(raw,cv2.COLOR_BGR2BGRA)
        if raw.shape[2] != 4: raise ValueError('Expected BGRA image')
        # Resize in premultiplied space to avoid dark transparent fringes.
        p = cv2.resize(prepare_texture(raw),(self.size,self.size),interpolation=cv2.INTER_LINEAR)
        a = p[:,:,3:4]
        rgb = np.divide(p[:,:,:3],a,out=np.zeros_like(p[:,:,:3]),where=a>1e-6)
        self.finish(); self.remember()
        self.image = np.clip(np.rint(np.concatenate([rgb,a],axis=2)*255),0,255).astype(np.uint8)
        self.material_map[:]=self.brush_material
        self.dirty = True

    def dab(self, x,y):
        radius, opacity, hardness, color = self.stroke_params
        s=self.size
        x0,x1=max(0,x-radius),min(s,x+radius+1)
        y0,y1=max(0,y-radius),min(s,y+radius+1)
        if x0>=x1 or y0>=y1: return
        yy,xx=np.ogrid[y0:y1,x0:x1]
        d=np.sqrt((xx-x)**2+(yy-y)**2)/max(radius,1)
        weight=np.clip((1-d)/max(1-hardness,0.02),0,1)
        weight *= self.surface[y0:y1,x0:x1]/255.0
        m=self.mask[y0:y1,x0:x1]
        np.maximum(m,np.rint(weight*255).astype(np.uint8),out=m)
        a=m.astype(np.float32)/255*opacity
        old=self.before[y0:y1,x0:x1].astype(np.float32)/255
        oa=old[:,:,3]
        if self.stroke_eraser:
            out_a=oa*(1-a)
            rgb=old[:,:,:3].copy(); rgb[out_a<=1e-6]=0
        else:
            out_a=a+oa*(1-a)
            premul=np.asarray(color,np.float32)[None,None,:]/255*a[:,:,None]+old[:,:,:3]*(oa*(1-a))[:,:,None]
            rgb=np.divide(premul,out_a[:,:,None],out=np.zeros_like(premul),where=out_a[:,:,None]>1e-6)
        old_mat=self.before_material[y0:y1,x0:x1].astype(np.float32)
        if self.stroke_eraser:
            mat=old_mat
        else:
            premat=self.stroke_material[None,None,:]*a[:,:,None]+old_mat*(oa*(1-a))[:,:,None]
            mat=np.divide(premat,out_a[:,:,None],out=np.zeros_like(premat),where=out_a[:,:,None]>1e-6)
        self.material_map[y0:y1,x0:x1]=np.clip(np.rint(mat),0,255).astype(np.uint8)
        self.image[y0:y1,x0:x1]=np.clip(np.rint(np.dstack((rgb,out_a))*255),0,255).astype(np.uint8)
        self.dirty=True

    def segment(self, x,y):
        if self.last is None: self.last=(x,y)
        a,b=self.last
        count=max(1,int(np.ceil(np.hypot(x-a,y-b)/max(1,self.stroke_params[0]*.22))))
        for t in np.linspace(0,1,count+1):
            self.dab(round(a+(x-a)*t),round(b+(y-b)*t))
        self.last=(x,y)

    def mouse(self,event,x,y,flags,param):
        self.cursor=(x,y)
        if event in (cv2.EVENT_LBUTTONDOWN,cv2.EVENT_RBUTTONDOWN):
            self.finish(); self.before=self.image.copy(); self.before_material=self.material_map.copy(); self.stroke_material=self.brush_material.copy(); self.mask.fill(0)
            self.stroke_params=self.params
            self.stroke_eraser=self.eraser or event==cv2.EVENT_RBUTTONDOWN
            self.segment(x,y)
        elif event==cv2.EVENT_MOUSEMOVE and self.before is not None:
            if flags & (cv2.EVENT_FLAG_LBUTTON|cv2.EVENT_FLAG_RBUTTON): self.segment(x,y)
            else: self.finish()
        elif event in (cv2.EVENT_LBUTTONUP,cv2.EVENT_RBUTTONUP) and self.before is not None:
            self.segment(x,y); self.finish()

    def preview(self, mirror=False, color=None, material=None):
        color=self.image if color is None else color
        material=self.material_map if material is None else material
        key=(self.revision,self.guide,mirror,self.map_view)
        if self._preview_key != key or self.dirty:
            a=color[:,:,3:4].astype(np.float32)/255
            display=color[:,:,:3] if self.map_view==0 else np.repeat(material[:,:,self.map_view-1:self.map_view],3,axis=2)
            out=np.rint(self.background*(1-a)+display*a).astype(np.uint8)
            if self.guide:
                l=self.lines.astype(np.float32)[:,:,None]/255*.48
                out=np.rint(out*(1-l)+np.array([65,65,65])*l).astype(np.uint8)
            if mirror: out=cv2.flip(out,1)
            if self.guide:
                for i in (1,33,263,61,291,152):
                    if i>=len(self.points): continue
                    x,y=self.points[i]; x=self.size-1-x if mirror else x; cv2.circle(out,(x,y),3,(50,180,255),-1)
                    cv2.putText(out,str(i),(x+4,y-4),cv2.FONT_HERSHEY_SIMPLEX,.35,(40,40,40),1,cv2.LINE_AA)
            self._preview_cache=out
            self._preview_key=key
        out=self._preview_cache.copy()
        if self.cursor is not None:
            x,y=self.cursor
            cursor=(self.size-1-x,y) if mirror else (x,y)
            cv2.circle(out,cursor,self.params[0],(20,20,20),2,cv2.LINE_AA)
            cv2.circle(out,cursor,self.params[0],(255,255,255),1,cv2.LINE_AA)
        return out


class FacePainter:
    """Pick the visible surface of the exact frame currently displayed."""
    def __init__(self, canvas):
        self.canvas = canvas
        self.pick = None
        self.mirror = False
        self.width = 0
        self.active = False
        self.last_screen = None
        self.cursor = None

    def finish(self):
        if self.active:
            self.canvas.finish()
        self.active = False
        self.last_screen = None

    def lookup(self, x, y):
        if self.pick is None:
            return None
        if self.mirror:
            x = self.width - 1 - x
        ox, oy = self.pick['origin']
        x, y = x-ox, y-oy
        mx, my = self.pick['x'], self.pick['y']
        if not (0 <= y < mx.shape[0] and 0 <= x < mx.shape[1]):
            return None
        u, v = float(mx[y,x]), float(my[y,x])
        if not (0 <= u <= self.canvas.size-1 and 0 <= v <= self.canvas.size-1):
            return None
        return round(u), round(v)

    def paint(self, x, y):
        # Sample screen path, not a straight line through unrelated UVs.
        a,b = self.last_screen or (x,y)
        count = max(1, int(np.ceil(np.hypot(x-a,y-b)/2)))
        for t in np.linspace(0,1,count+1):
            uv = self.lookup(round(a+(x-a)*t), round(b+(y-b)*t))
            if uv is None:
                self.canvas.last = None
                continue
            prev = self.canvas.last
            # Avoid connecting across occlusion boundaries or UV jumps.
            if prev is not None and np.hypot(uv[0]-prev[0],uv[1]-prev[1]) > max(8,self.canvas.stroke_params[0]):
                self.canvas.last = None
            self.canvas.segment(*uv)
        self.last_screen = (x,y)

    def mouse(self,event,x,y,flags,param):
        self.cursor = (x,y)
        uv = self.lookup(x,y)
        self.canvas.cursor = uv
        if event in (cv2.EVENT_LBUTTONDOWN,cv2.EVENT_RBUTTONDOWN):
            self.finish(); self.canvas.finish()
            if uv is None: return
            c = self.canvas
            c.before = c.image.copy(); c.before_material=c.material_map.copy(); c.stroke_material=c.brush_material.copy(); c.mask.fill(0)
            c.stroke_params = c.params
            c.stroke_eraser = c.eraser or event == cv2.EVENT_RBUTTONDOWN
            self.active = True
            self.paint(x,y)
        elif event == cv2.EVENT_MOUSEMOVE and self.active:
            if flags & (cv2.EVENT_FLAG_LBUTTON|cv2.EVENT_FLAG_RBUTTON):
                self.paint(x,y)
            else: self.finish()
        elif event in (cv2.EVENT_LBUTTONUP,cv2.EVENT_RBUTTONUP) and self.active:
            self.paint(x,y); self.finish()



from region_fill import build_regions, fill as fill_region, protected_surface, resize_region, paired_region
import tkinter as tk
from tkinter import ttk, filedialog, simpledialog
from layers import Layer, composite

class LayerCanvas(Canvas):
    LIMIT=16
    HISTORY_BYTES=128*1024*1024
    def __init__(self,*args):
        super().__init__(*args)
        self.layers=[Layer('Makeup 1',self.image,self.material_map)]
        self.active=0; self._merged=None

    def bind_layer(self):
        self.image=self.layers[self.active].color
        self.material_map=self.layers[self.active].material

    def snapshot(self):
        return ([l.clone() for l in self.layers],self.active)

    def push(self,stack,state):
        stack.append(state)
        def size(s): return sum(l.color.nbytes+l.material.nbytes for l in s[0])
        while len(stack)>20 or (len(stack)>1 and sum(map(size,stack))>self.HISTORY_BYTES): stack.pop(0)

    def remember(self):
        self.push(self.undo_stack,self.snapshot()); self.redo_stack.clear()

    def finish(self):
        if self.before is not None:
            if not np.array_equal(self.before,self.image) or not np.array_equal(self.before_material,self.material_map):
                state=self.snapshot(); l=state[0][self.active]; l.color=self.before; l.material=self.before_material
                self.push(self.undo_stack,state); self.redo_stack.clear()
            self.before=None; self.before_material=None; self.last=None

    def restore(self,state):
        self.layers,self.active=state; self.bind_layer(); self.dirty=True

    def undo(self):
        self.finish()
        if self.undo_stack: self.push(self.redo_stack,self.snapshot()); self.restore(self.undo_stack.pop())

    def redo(self):
        self.finish()
        if self.redo_stack: self.push(self.undo_stack,self.snapshot()); self.restore(self.redo_stack.pop())

    def editable(self):
        l=self.layers[self.active]; return l.visible and not l.locked

    def select(self,i):
        self.finish(); self.active=i; self.bind_layer()

    def edit_layer(self,action,value=None):
        self.finish(); l=self.layers[self.active]
        if action in ('add','duplicate') and len(self.layers)>=self.LIMIT: return 'Layer limit reached (16)'
        if action=='delete' and len(self.layers)==1: return 'Keep at least one layer'
        if action=='up' and self.active==len(self.layers)-1 or action=='down' and self.active==0: return 'Already at edge'
        if action in ('delete','rename','opacity','up','down') and l.locked: return 'Unlock layer first'
        self.remember()
        if action=='add':
            self.layers.insert(self.active+1,Layer(f'Makeup {len(self.layers)+1}',np.zeros_like(self.image),np.full_like(self.material_map,0))); self.active+=1
        elif action=='duplicate':
            new=l.clone(); new.name+=' copy'; new.locked=False; self.layers.insert(self.active+1,new); self.active+=1
        elif action=='delete': self.layers.pop(self.active); self.active=min(self.active,len(self.layers)-1)
        elif action=='rename': l.name=str(value)[:80]
        elif action=='opacity': l.opacity=float(np.clip(value,0,1))
        elif action=='visibility': l.visible=not l.visible
        elif action=='lock': l.locked=not l.locked
        elif action in ('up','down'):
            j=self.active+(1 if action=='up' else -1); self.layers[self.active],self.layers[j]=self.layers[j],l; self.active=j
        self.bind_layer(); self.dirty=True; return 'Layer '+action

    def merged(self):
        if self.dirty or self._merged is None: self._merged=composite(self.layers)
        return self._merged

    def preview(self,mirror=False):
        return super().preview(mirror,*self.merged())

    def clear(self):
        if self.editable(): super().clear()

    def load(self,path):
        self.finish()
        if path.suffix.lower()=='.npz':
            with np.load(path,allow_pickle=False) as d:
                if 'layer_colors' in d:
                    colors=d['layer_colors']; mats=d['layer_materials']; names=d['layer_names']; opacity=d['layer_opacity']; visible=d['layer_visible']; locked=d['layer_locked']; active=int(d['active_layer'])
                    n=len(colors)
                    if not 1<=n<=self.LIMIT or colors.shape!=(n,*self.image.shape) or mats.shape!=(n,*self.material_map.shape) or colors.dtype!=np.uint8 or mats.dtype!=np.uint8 or any(x.shape!=(n,) for x in (names,opacity,visible,locked)) or not np.isfinite(opacity).all() or not 0<=active<n: raise ValueError('Invalid layer project or canvas size')
                    layers=[Layer(str(names[i]),colors[i].copy(),mats[i].copy(),float(np.clip(opacity[i],0,1)),bool(visible[i]),bool(locked[i])) for i in range(n)]
                else: layers=None
            if layers is not None:
                self.remember(); self.layers=layers; self.active=active; self.bind_layer(); self.dirty=True; return
        if not self.editable(): raise ValueError('Select a visible unlocked layer first')
        super().load(path)
        self.layers[self.active].color=self.image; self.layers[self.active].material=self.material_map

    def save_project(self,path):
        self.finish(); color,mat=self.merged()
        np.savez_compressed(path,color=color,material=mat,layer_colors=np.stack([l.color for l in self.layers]),layer_materials=np.stack([l.material for l in self.layers]),layer_names=np.array([l.name for l in self.layers]),layer_opacity=np.array([l.opacity for l in self.layers]),layer_visible=np.array([l.visible for l in self.layers]),layer_locked=np.array([l.locked for l in self.layers]),active_layer=self.active,version=10)


class StudioUI:
    def __init__(self, canvas, painter, args):
        self.root=tk.Tk(); self.root.title('Facial Material Studio V10.3')
        self.root.geometry(f"{min(1800,self.root.winfo_screenwidth()-70)}x{min(1000,self.root.winfo_screenheight()-100)}")
        self.root.protocol('WM_DELETE_WINDOW',lambda:self.pending.append('quit'))
        self.native_preview=True; self.pending=[]; self.tool='brush'; self.mirror=True; self.region=tk.StringVar(value='Auto (click region)'); self.regions=build_regions(canvas.points,canvas.surface); self.canvas=canvas; self.painter=painter; self.args=args; self.vars={}; self.buttons={}; self.transforms={}; self.guide_region=tk.BooleanVar(value=True); self.active_view=None
        self.allowed=protected_surface(canvas.points,canvas.surface); self.region_cache={}; self.offset=tk.IntVar(value=0); self.symmetry=tk.BooleanVar(value=False); self.region_erase=tk.BooleanVar(value=False)
        bar=ttk.Frame(self.root,padding=5); bar.pack(fill='x')
        for text,action in [('Brush','brush'),('Eraser','eraser'),('Paint bucket','bucket'),('Undo','undo'),('Redo','redo'),('Clear','clear'),('Import','import'),('Save PNG + NPZ','save'),('Snapshot','snapshot'),('Exit','quit')]: self.button(bar,text,action).pack(side='left',padx=2)
        body=ttk.Panedwindow(self.root,orient='horizontal'); body.pack(fill='both',expand=True)
        views=ttk.Panedwindow(body,orient='horizontal'); body.add(views,weight=5)
        uvbox=ttk.LabelFrame(views,text='UV texture',width=420,height=500); livebox=ttk.LabelFrame(views,text='Live makeup / direct painting',width=720,height=500); views.add(uvbox,weight=2); views.add(livebox,weight=3)
        self.uv=tk.Label(uvbox,bg='#26282c',bd=0,highlightthickness=0); self.uv.place(x=0,y=0,relwidth=1,relheight=1)
        self.live=tk.Label(livebox,bg='#26282c',bd=0,highlightthickness=0); self.live.place(x=0,y=0,relwidth=1,relheight=1)
        for widget,which in [(self.uv,'uv'),(self.live,'live')]:
            for seq,event,flags in [('<ButtonPress-1>',cv2.EVENT_LBUTTONDOWN,1),('<B1-Motion>',cv2.EVENT_MOUSEMOVE,1),('<ButtonRelease-1>',cv2.EVENT_LBUTTONUP,0),('<ButtonPress-3>',cv2.EVENT_RBUTTONDOWN,2),('<B3-Motion>',cv2.EVENT_MOUSEMOVE,2),('<ButtonRelease-3>',cv2.EVENT_RBUTTONUP,0),('<Motion>',cv2.EVENT_MOUSEMOVE,0)]:
                widget.bind(seq,lambda e,w=widget,k=which,t=event,f=flags:self.mouse(e,w,k,t,f))
        side=ttk.Frame(body,width=310); body.add(side,weight=0)
        scroll=tk.Canvas(side,width=290,highlightthickness=0); sb=ttk.Scrollbar(side,orient='vertical',command=scroll.yview); scroll.configure(yscrollcommand=sb.set); sb.pack(side='right',fill='y'); scroll.pack(side='left',fill='both',expand=True)
        controls=ttk.Frame(scroll,padding=7); win=scroll.create_window((0,0),window=controls,anchor='nw'); controls.bind('<Configure>',lambda e:scroll.configure(scrollregion=scroll.bbox('all'))); scroll.bind('<Configure>',lambda e:scroll.itemconfigure(win,width=e.width))
        def group(title):
            f=ttk.LabelFrame(controls,text=title,padding=5); f.pack(fill='x',pady=4); return f
        g=group('Layers (top to bottom)'); self.layer_list=tk.Listbox(g,height=5,exportselection=False); self.layer_list.pack(fill='x'); self.layer_list.bind('<<ListboxSelect>>',self.select_layer)
        self.grid_buttons(g,[('New','layer_add'),('Duplicate','layer_duplicate'),('Delete','layer_delete'),('Rename','layer_rename'),('Move up','layer_up'),('Move down','layer_down'),('Show / hide','layer_visibility'),('Lock / unlock','layer_lock'),('Opacity...','layer_opacity')]); self.layer_key=None; self.sync_layers()
        g=group('Region fill'); ttk.Combobox(g,textvariable=self.region,values=['Auto (click region)',*self.regions],state='readonly').pack(fill='x'); self.button(g,'Fill selected region','fill').pack(fill='x'); ttk.Checkbutton(g,text='Show region guides (UV only)',variable=self.guide_region).pack(anchor='w'); self.slider(g,'Feather',3,30)
        tk.Scale(g,label='Region offset (UV px)',from_=-30,to=80,orient='horizontal',variable=self.offset,highlightthickness=0).pack(fill='x')
        ttk.Button(g,text='Reset offset',command=lambda:self.offset.set(0)).pack(fill='x')
        ttk.Checkbutton(g,text='Pair left / right regions',variable=self.symmetry).pack(anchor='w')
        ttk.Checkbutton(g,text='Erase region instead of paint',variable=self.region_erase).pack(anchor='w')
        g=group('Brush');
        for name,val,limit in [('Radius',20,100),('Brush alpha',80,100),('Hardness',65,100),('Red',190,255),('Green',35,255),('Blue',55,255),('Makeup alpha',85,100)]: self.slider(g,name,val,limit)
        g=group('Material'); self.sphere=tk.Label(g,bg='#232323'); self.sphere.pack(); self.grid_buttons(g,[('Matte','matte'),('Glossy','glossy'),('Metallic','metallic')]);
        for name,val,limit in [('Roughness',45,100),('Metallic',0,100),('Specular',50,100),('Light angle',65,180),('Material strength',100,100)]: self.slider(g,name,val,limit)
        g=group('Preview / rendering'); self.grid_buttons(g,[('Makeup','makeup'),('Mirror','mirror'),('Freeze','freeze'),('Lighting','lighting'),('Material','material'),('Z-buffer','depth'),('Eye/mouth mask','openings'),('UV grid','guide'),('Native preview','native_preview')]); self.slider(g,'Lighting',70,100)
        g=group('UV channel'); self.grid_buttons(g,[('Color','map_color'),('Roughness','map_rough'),('Metallic','map_metal'),('Specular','map_spec')]); self.status=tk.StringVar(value='Ready'); ttk.Label(self.root,textvariable=self.status,anchor='w',padding=5).pack(fill='x'); self.root.update_idletasks()
    def select_layer(self,event=None):
        sel=self.layer_list.curselection()
        if sel: self.pending.append(('layer_select',len(self.canvas.layers)-1-sel[0]))
    def sync_layers(self):
        c=self.canvas; key=(c.active,tuple((l.name,l.visible,l.locked,l.opacity) for l in c.layers))
        if key==self.layer_key:return
        self.layer_key=key; self.layer_list.delete(0,'end')
        for l in reversed(c.layers): self.layer_list.insert('end',f"{'ON' if l.visible else 'OFF'} | {'LOCK' if l.locked else 'EDIT'} | {l.name} | {l.opacity:.0%}")
        self.layer_list.selection_set(len(c.layers)-1-c.active)
    def region_mask(self,name):
        name=paired_region(name) if self.symmetry.get() else name
        offset=self.offset.get()
        if getattr(self,'cached_offset',None)!=offset:
            self.region_cache.clear(); self.cached_offset=offset
        if name not in self.region_cache:
            self.region_cache[name]=resize_region(self.regions[name],self.allowed,offset)
        return self.region_cache[name]
    def apply_region(self,name):
        self.painter.finish(); self.canvas.finish()
        if not self.canvas.editable(): return 'Select a visible unlocked layer'
        ok=fill_region(self.canvas,self.region_mask(name),self.vars['Feather'].get(),erase=self.region_erase.get())
        return ('Erased ' if self.region_erase.get() else 'Filled ')+name if ok else 'Empty region or zero opacity'
    def button(self,parent,text,action):
        b=ttk.Button(parent,text=text,command=lambda:self.pending.append(action)); self.buttons[action]=(b,text); return b
    def grid_buttons(self,parent,items):
        row=ttk.Frame(parent); row.pack(fill='x'); parent=row
        for i,(text,action) in enumerate(items): self.button(parent,text,action).grid(row=i//2,column=i%2,sticky='ew',padx=2,pady=2)
        parent.columnconfigure(0,weight=1); parent.columnconfigure(1,weight=1)
    def slider(self,parent,name,val,limit):
        v=tk.IntVar(value=val); self.vars[name]=v; tk.Scale(parent,label=name,from_=0,to=limit,orient='horizontal',variable=v,highlightthickness=0).pack(fill='x')
    def show(self,widget,img,maximum=None):
        h,w=img.shape[:2]; aw,ah=widget.winfo_width(),widget.winfo_height()
        if maximum: aw,ah=maximum
        elif aw<10 or ah<10: aw,ah=w,h
        scale=min(aw/w,ah/h, (1 if self.native_preview else self.args.display_scale) if widget is self.live else 2); dw,dh=max(1,int(w*scale)),max(1,int(h*scale)); resized=cv2.resize(img,(dw,dh),interpolation=cv2.INTER_LINEAR) if (dw,dh)!=(w,h) else img
        rgb=cv2.cvtColor(resized,cv2.COLOR_BGR2RGB); ppm=f'P6\n{dw} {dh}\n255\n'.encode()+rgb.tobytes(); photo=tk.PhotoImage(data=ppm,format='PPM'); widget.configure(image=photo); widget.image=photo; self.transforms[widget]=(w,h,dw,dh)
    def mouse(self,e,widget,which,event,flags):
        if widget not in self.transforms:return
        w,h,dw,dh=self.transforms[widget]; x=int(np.floor((e.x-(widget.winfo_width()-dw)/2)*w/dw)); y=int(np.floor((e.y-(widget.winfo_height()-dh)/2)*h/dh)); valid=0<=x<w and 0<=y<h
        c=self.canvas; p=self.painter
        if not c.editable(): return
        if self.tool=='bucket' and event==cv2.EVENT_LBUTTONDOWN:
            p.finish(); c.finish()
            uv=(c.size-1-x if self.mirror else x,y) if which=='uv' and valid else p.lookup(x,y) if which=='live' and valid else None
            if uv is None:return
            name=self.region.get()
            if name.startswith('Auto'):
                names=[k for k in self.regions if not k.startswith('Both')]
                hits=[k for k in names if self.region_mask(k)[uv[1],uv[0]]>0]
                name=next((k for k in hits if self.regions[k][uv[1],uv[0]]>0),None)
                if name is None and hits: name=hits[0]
            if name in self.regions and self.region_mask(name)[uv[1],uv[0]]>0: self.pending.append(('bucket_fill',name))
            return
        if self.tool=='bucket' and not (event==cv2.EVENT_RBUTTONDOWN or flags&2 or event==cv2.EVENT_RBUTTONUP):return
        if not valid:
            if event in (cv2.EVENT_LBUTTONUP,cv2.EVENT_RBUTTONUP) or self.active_view: p.finish(); c.finish(); self.active_view=None
            return
        if event in (cv2.EVENT_LBUTTONDOWN,cv2.EVENT_RBUTTONDOWN): self.active_view=which; p.finish(); c.finish()
        if self.active_view not in (None,which):return
        if which=='uv': c.mouse(event,c.size-1-x if self.mirror else x,y,flags,None)
        else:p.mouse(event,x,y,flags,None)
        if event in (cv2.EVENT_LBUTTONUP,cv2.EVENT_RBUTTONUP):self.active_view=None
    def refresh(self,states,status):
        self.mirror=states['mirror'];
        if self.status.get()!=status: self.status.set(status)
        self.sync_layers()
        active={**states,'brush':self.tool=='brush','eraser':self.tool=='eraser','bucket':self.tool=='bucket','guide':self.canvas.guide,**{k:self.canvas.map_view==i for i,k in enumerate(('map_color','map_rough','map_metal','map_spec'))}}
        refresh_key=tuple(active.items())
        if getattr(self,'refresh_key',None)==refresh_key: return
        self.refresh_key=refresh_key
        for key,(b,label) in self.buttons.items():
            if key=='freeze':text='Resume' if states[key] else 'Freeze'
            elif key in active:text=('● ' if active[key] else '○ ')+label
            else:text=label
            if b.cget('text')!=text:b.configure(text=text)
    def uv_image(self):
        out=self.canvas.preview(self.mirror)
        if self.guide_region.get() and self.tool=='bucket':
            chosen=self.region.get(); names=[chosen] if chosen in self.regions else [k for k in self.regions if not k.startswith('Both')]
            key=(tuple(names),self.offset.get(),self.symmetry.get(),self.mirror)
            if getattr(self,'contour_key',None)!=key:
                self.contours=[]
                for name in names:
                    m=self.region_mask(name); m=cv2.flip(m,1) if self.mirror else m
                    contours,_=cv2.findContours(m,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE); self.contours.extend(contours)
                self.contour_key=key
            cv2.drawContours(out,self.contours,-1,(40,220,255),1,cv2.LINE_AA)
        return out
    def update_uv(self):
        c=self.canvas
        key=(c.revision,c.cursor,c.params[0],c.guide,c.map_view,self.mirror,self.tool,self.guide_region.get(),self.region.get(),self.offset.get(),self.symmetry.get(),self.uv.winfo_width(),self.uv.winfo_height())
        if getattr(self,'uv_display_key',None)!=key:
            self.show(self.uv,self.uv_image()); self.uv_display_key=key

def main():
    p=argparse.ArgumentParser(description="Facial Material Studio V10.3")
    p.add_argument('--texture',default=None,help='Optional initial UV texture')
    p.add_argument('--camera',type=int,default=0)
    p.add_argument('--width',type=int,default=640)
    p.add_argument('--height',type=int,default=480)
    p.add_argument('--size',type=int,default=640,choices=[512,640,768,1024])
    p.add_argument('--display-scale',type=int,choices=[1,2],default=2)
    p.add_argument('--backend',choices=['numpy','numba'],default='numba')
    p.add_argument('--sync-camera', action='store_true', help=argparse.SUPPRESS)  # legacy launch compatibility
    args=p.parse_args()
    import mediapipe as mp
    backend=args.backend
    if backend=='numba':
        print('Warming up Numba rasterizer...')
        points=np.array([[0,0],[3,0],[0,3]],np.float32)
        z=np.zeros(3,np.float32); uv=points.copy(); triangles=np.array([[0,1,2]],np.int32)
        rasterize_numba(points,z,uv,triangles,4,4,True,None,None)
        normals=np.tile(np.array([0,0,1],np.float32),(3,1))
        rasterize_numba(points,z,uv,triangles,4,4,True,normals,np.zeros((4,4,3),np.float32))
    data=json.loads((ROOT/'assets/face_mesh.json').read_text())
    faces=np.asarray(data['indices'],np.int32).reshape(-1,3)
    uvs=np.asarray(data['uvs'],np.float32).reshape(-1,2)
    n=int(data['vertex_count'])
    canvas=LayerCanvas(args.size,uvs,faces)
    painter=FacePainter(canvas)
    if args.texture: canvas.load(ROOT/args.texture)
    outdir=ROOT/'assets/textures'; outdir.mkdir(parents=True,exist_ok=True)
    options=mp.tasks.vision.FaceLandmarkerOptions(base_options=mp.tasks.BaseOptions(model_asset_path=str(ROOT/'models/face_landmarker.task')),running_mode=mp.tasks.vision.RunningMode.VIDEO,num_faces=1)
    cap=cv2.VideoCapture(args.camera)
    try:
        if not cap.isOpened(): raise RuntimeError('Cannot open camera')
        cap.set(cv2.CAP_PROP_FRAME_WIDTH,args.width); cap.set(cv2.CAP_PROP_FRAME_HEIGHT,args.height)
        ui=StudioUI(canvas,painter,args)
        capture_stamp=0; age_sum=0.; age_count=0
        print('Camera mode: synchronous; optimized shader enabled')
        print(f'Requested camera {args.width}x{args.height}; reported {cap.get(cv2.CAP_PROP_FRAME_WIDTH):.0f}x{cap.get(cv2.CAP_PROP_FRAME_HEIGHT):.0f} @ {cap.get(cv2.CAP_PROP_FPS):.1f} FPS')
        lighting=True; status="Ready"; material_enabled=True; sphere_key=None; sphere_panel=None
        mirror=enable=depth=protect=True
        frozen=False; vertices=None; frame=None
        last_ts=-1; last=time.perf_counter(); fps=0.; prepared=None; timings=np.zeros(5); timing_count=0; timing_start=time.perf_counter(); hud=""
        print('Paint in UV or live preview. All commands are in the studio window.')
        with mp.tasks.vision.FaceLandmarker.create_from_options(options) as tracker:
            while True:
                frame_start=time.perf_counter()
                if not frozen:
                    ok,frame=cap.read()
                    capture_stamp=time.perf_counter_ns()
                    if not ok: break
                else:
                    cap.grab()  # drain camera while editing the frozen frame
                capture_ms=(time.perf_counter()-frame_start)*1000
                get=lambda name: ui.vars[name].get()
                canvas.params=(max(1,get('Radius')),get('Brush alpha')/100,get('Hardness')/100,(get('Blue'),get('Green'),get('Red')))
                mg=get
                mat=dict(roughness=mg('Roughness')/100, metallic=mg('Metallic')/100,
                         specular=mg('Specular')/100, azimuth=mg('Light angle')-90,
                         strength=mg('Material strength')/100)
                canvas.brush_material=np.rint(np.array([mat["roughness"],mat["metallic"],mat["specular"]])*255).astype(np.uint8)
                key=(canvas.params[3],tuple(mat.values()),material_enabled)
                if key!=sphere_key:
                    ball=sphere_preview(canvas.params[3],mat,180,material_enabled)
                    sphere_panel=np.full((220,300,3),35,np.uint8)
                    sphere_panel[0:180,60:240]=ball
                    cv2.putText(sphere_panel,'Material ON' if material_enabled else 'Material OFF',(10,200),cv2.FONT_HERSHEY_SIMPLEX,.55,(230,230,230),1,cv2.LINE_AA)
                    sphere_key=key
                    ui.show(ui.sphere, sphere_panel, (220, 165))
                compose_ms=0.
                if canvas.dirty:
                    ct=time.perf_counter()
                    merged_color,merged_material=canvas.merged(); prepared=prepare_texture(merged_color); prepared_material=merged_material.astype(np.float32)/255*prepared[:,:,3:4]; canvas.dirty=False; canvas.revision+=1
                    compose_ms=(time.perf_counter()-ct)*1000
                infer=0.
                if not frozen:
                    ts=max(last_ts+1,capture_stamp//1_000_000); last_ts=ts
                    t=time.perf_counter()
                    detected=tracker.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB,data=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)),ts)
                    infer=(time.perf_counter()-t)*1000
                    vertices=None
                    if detected.face_landmarks:
                        raw=np.asarray([[v.x,v.y,v.z] for v in detected.face_landmarks[0][:n]],np.float32)
                        if len(raw)==n and np.isfinite(raw).all():
                            vertices=raw
                result=frame.copy(); render=0.; painter.pick=None
                if vertices is not None:
                    t=time.perf_counter()
                    result,_,_,painter.pick=warp_texture(frame,vertices,faces,uvs,merged_color,get('Makeup alpha')/100 if enable else 0,depth_test=depth,protect_openings=protect,prepared_texture=prepared,return_pick=True,lighting_strength=get('Lighting')/100 if lighting else 0,backend=backend,preview_only=True,material=mat if material_enabled and mat['strength']>0 else None,prepared_material=prepared_material,fast_shader=True)
                    render=(time.perf_counter()-t)*1000
                if painter.pick is None: painter.finish()
                painter.width=frame.shape[1]; painter.mirror=mirror
                now=time.perf_counter(); instantaneous=1/max(now-last,1e-6); last=now
                fps=instantaneous if fps==0 else .9*fps+.1*instantaneous
                gui_start=time.perf_counter()
                view=cv2.flip(result,1) if mirror else result.copy()
                for i,text in enumerate([f'{backend} | {"Edit Hz" if frozen else "FPS"} {fps:.1f} | Track {infer:.1f} ms | Render {render:.1f} ms',f'Makeup {enable} | Z {depth} | Openings {protect} | Light {lighting} | Face {vertices is not None}']):
                    cv2.putText(view,text,(8,20+i*22),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,255,0),1,cv2.LINE_AA)
                cv2.putText(view,f'{"FROZEN" if frozen else "LIVE"}',(8,64),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,220,255),1,cv2.LINE_AA)
                if painter.cursor is not None:
                    x,y=painter.cursor
                    valid=painter.lookup(x,y) is not None
                    cv2.circle(view,(x,y),5,(0,255,0) if valid else (0,0,255),1,cv2.LINE_AA)
                if hud: cv2.putText(view,hud,(8,84),cv2.FONT_HERSHEY_SIMPLEX,.42,(0,220,255),1,cv2.LINE_AA)
                ui.mirror=mirror
                ui.update_uv()
                ui.show(ui.live,view)
                states=dict(freeze=frozen,material=material_enabled,makeup=enable,mirror=mirror,lighting=lighting,depth=depth,openings=protect,native_preview=ui.native_preview)
                ui.refresh(states,status)
                try: ui.root.update()
                except tk.TclError: break
                gui_ms=(time.perf_counter()-gui_start)*1000
                timings+=np.array([capture_ms,infer,render,compose_ms,gui_ms]); timing_count+=1
                if not frozen:
                    age_sum+=(time.perf_counter_ns()-capture_stamp)/1e6; age_count+=1
                if time.perf_counter()-timing_start>=2:
                    elapsed=time.perf_counter()-timing_start
                    a=timings/timing_count
                    measured_fps=timing_count/elapsed
                    other=max(0.,elapsed*1000/timing_count-float(a.sum()))
                    age=f"{age_sum/age_count:.2f} ms" if age_count else "n/a"
                    rate_label="Edit Hz" if frozen else "FPS"
                    hud=f'Cam {a[0]:.1f} | Compose {a[3]:.1f} | GUI {a[4]:.1f} ms'
                    print(f'{rate_label} {measured_fps:.1f} | Camera {a[0]:.2f} | Track {a[1]:.2f} | Render {a[2]:.2f} | Compose {a[3]:.2f} | GUI {a[4]:.2f} ms | Other {other:.2f} | Read-to-GUI {age} | Frozen {frozen} | Layers {len(canvas.layers)} | Native {ui.native_preview}',flush=True)
                    timings.fill(0); timing_count=0; timing_start=time.perf_counter(); age_sum=0.; age_count=0
                action=ui.pending.pop(0) if ui.pending else None
                if isinstance(action,tuple):
                    kind,name=action
                    if kind=='layer_select':
                        painter.finish(); canvas.finish()
                        if 0<=name<len(canvas.layers): canvas.select(name)
                    else: status=ui.apply_region(name)
                    action=None
                if action=='quit': break
                if action is not None:
                    painter.finish(); canvas.finish(); status=action.replace('_',' ').capitalize()
                if action and action.startswith('layer_'):
                    kind=action[6:]; value=None
                    if kind=='rename': value=simpledialog.askstring('Layer name','Name:',initialvalue=canvas.layers[canvas.active].name,parent=ui.root)
                    elif kind=='opacity':
                        value=simpledialog.askinteger('Layer opacity','Opacity (0–100):',initialvalue=round(canvas.layers[canvas.active].opacity*100),minvalue=0,maxvalue=100,parent=ui.root)
                        if value is not None: value/=100
                    if kind not in ('rename','opacity') or value is not None: status=canvas.edit_layer(kind,value)
                elif action=='freeze':
                    canvas.finish()
                    if frozen or vertices is not None:
                        frozen=not frozen; painter.pick=None
                        timings.fill(0); timing_count=0; timing_start=time.perf_counter(); age_sum=0.; age_count=0
                    else: status='Cannot freeze: no face detected'
                elif action=='material': material_enabled=not material_enabled
                elif action in ('matte','glossy','metallic'):
                    vals={'matte':(90,0,15),'glossy':(18,0,90),'metallic':(35,85,80)}[action]
                    for name,val in zip(('Roughness','Metallic','Specular'),vals): ui.vars[name].set(val)
                elif action in ('map_color','map_rough','map_metal','map_spec'):
                    canvas.map_view=('map_color','map_rough','map_metal','map_spec').index(action)
                elif action in ('brush','eraser','bucket'): canvas.eraser=action=='eraser'; ui.tool=action
                elif action=='fill':
                    name=ui.region.get()
                    if name in ui.regions: status=ui.apply_region(name)
                    else: status='Choose a region first'
                elif action=='undo': canvas.undo()
                elif action=='redo': canvas.redo()
                elif action=='clear': canvas.clear()
                elif action=='guide': canvas.guide=not canvas.guide
                elif action=='makeup': enable=not enable
                elif action=='mirror': canvas.finish(); mirror=not mirror
                elif action=='lighting': lighting=not lighting
                elif action=='native_preview': ui.native_preview=not ui.native_preview
                elif action=='openings': protect=not protect
                elif action=='depth': depth=not depth
                elif action=='save':
                    canvas.finish(); path=outdir/f'custom_makeup_{time.time_ns()}.png'
                    if not cv2.imwrite(str(path),canvas.merged()[0]): status='Save failed'; print(status,path)
                    else:
                        project=path.with_suffix('.npz'); canvas.save_project(project)
                        status='Saved PNG + NPZ'; print('Saved:',path,project)
                elif action=='snapshot':
                    path=ROOT/'assets'/f'editor_preview_{time.time_ns()}.png'; status='Snapshot saved' if cv2.imwrite(str(path),result) else 'Snapshot failed'; print(status,path)
                elif action=='import':
                    canvas.finish()
                    try:
                        path=filedialog.askopenfilename(parent=ui.root,filetypes=[('Makeup project / images','*.npz *.png *.jpg *.jpeg')])
                        if path: canvas.load(Path(path)); status='Imported '+Path(path).name
                        else: status='Import cancelled'
                    except Exception as e: status='Import failed: '+str(e); print(status)
    finally:
        cap.release()
        if 'ui' in locals():
            try: ui.root.destroy()
            except tk.TclError: pass

if __name__=='__main__': main()
