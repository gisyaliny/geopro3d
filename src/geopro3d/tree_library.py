"""Branching broadleaf tree library (3 crown forms x 3 levels of detail) as an indexed glTF with vertex colours.

Ported unchanged in geometry from UCA-3D scripts/game_tree_library.py (same author). Each prototype is
normalised to crown radius 1 and height 1, so a LiDAR tree (height, crown radius) scales it directly.
Forms: 0 spreading, 1 vase, 2 upright. Levels per form: near, mid, distant.
"""
import json
import math
import random
import struct
from pathlib import Path

import numpy as np

NAMES=("Spreading canopy","Vase canopy","Upright canopy")
HUES=(("#345538","#4b713d","#668649","#788e48","#96a45c"),
      ("#355c42","#466d4c","#597e55","#719366","#90a86c"),
      ("#42553a","#5b703d","#748849","#91a25a","#a5ac66"))
BARK=("#4c4237","#625344","#76624c")
UP=np.array((0.,0.,1.))

def vec(x,y,z):return np.array((x,y,z),dtype=float)
def direction(a):return vec(math.cos(a),math.sin(a),0.)
def norm(v):return v/max(np.linalg.norm(v),1.e-8)

class Mesh:
    def __init__(self):
        self.verts=[];self.faces=[];self.colors=[]

    def polygon(self,points,color):
        start=len(self.verts);self.verts.extend(points);self.colors.extend([color]*len(points))
        for i in range(1,len(points)-1):self.faces.append((start,start+i,start+i+1))

    def stem(self,points,radii,facets,color):
        rings=[]
        for i,p in enumerate(points):
            v=norm(points[min(i+1,len(points)-1)]-points[max(0,i-1)])
            a=norm(np.cross(v,vec(1,0,.16)));b=norm(np.cross(v,a))
            rings.append([p+radii[i]*(a*math.cos(j*math.tau/facets)+b*math.sin(j*math.tau/facets)) for j in range(facets)])
        for lo,hi in zip(rings,rings[1:]):
            for j in range(facets):
                k=(j+1)%facets
                self.polygon((lo[j],lo[k],hi[k],hi[j]),color)
        self.polygon(rings[-1],color)

    def leaf(self,base,axis,across,wide,tint):
        # Creased, pointed leaf. Both sides are rendered, so the crown works
        # below the branches, from the side or from above without alpha sorting.
        center=base+axis*.44-UP*wide*.26
        start=len(self.verts)
        self.verts.extend((base,center-across*wide,base+axis,center+across*wide))
        self.colors.extend([tint]*4);self.faces.extend(((start,start+1,start+2),(start,start+2,start+3)))

def prototypes(kind):
    rng=random.Random(2067+kind*241);near,far,sky=Mesh(),Mesh(),Mesh();tones=HUES[kind]
    # Work in metres for a typical 10 m tree. Normalize only after both LODs
    # are finished, so near and distant versions share crown and root anchors.
    trunk=[vec(0,0,0),vec(-.08,.06,.35),vec(.12,-.05,2.05),
           vec(-.08,.09,3.88),vec(.33,.17,5.67),vec(.24,.39,7.34),vec(.13,.37,8.9)]
    for mesh,facets in ((near,8),(far,5)):
        mesh.stem(trunk,[.31,.245,.205,.157,.101,.059,.021],facets,BARK[1])
    sky.stem([trunk[0],trunk[3],trunk[-1]],[.26,.17,.035],3,BARK[1])
    for i in range(5):
        a=i*math.tau/5+.32;d=direction(a);v=direction(a+math.pi/2)
        near.polygon((.48*d+.05*v,.22*d+.16*v+UP*.03,.15*d+UP*.65,.21*d-.16*v+UP*.02),BARK[1])
    limb_count=(14,13,16)[kind]
    leaf_rng=random.Random(1123+kind)
    for j in range(limb_count):
        u=j/(limb_count-1);a=j*2.39996323+rng.uniform(-.23,.23)
        out=direction(a);side=direction(a+math.pi/2)
        low=(2.25,2.02,2.8)[kind]+u*(5.5,5.6,5.6)[kind]
        foot=vec(.16*math.sin(u*8),.22*u,low)
        spread=(3.65,3.05,2.62)[kind]*(1-.70*u**1.7)*rng.uniform(.84,1.13)
        rise=(1.50,2.38,1.73)[kind]*(1-.26*u)
        inner=foot+out*spread*.29+side*rng.uniform(-.22,.22)+UP*rise*.68
        elbow=foot+out*spread*.72+side*rng.uniform(-.36,.36)+UP*rise*.83
        tip=foot+out*spread+UP*rise
        wood=BARK[1 if j%4 else 2];rad=(.111-.053*u)
        near.stem([foot,inner,elbow,tip],[rad,rad*.76,rad*.49,rad*.14],6,wood)
        far.stem([foot,tip],[rad*1.04,rad*.15],3,wood)
        for fork in range(3):
            k=(-1,0,1)[fork];origin=(inner,elbow,inner)[fork]
            reach=spread*(.39 if not k else .49)
            run=(out+side*k*.75)*reach
            mid=origin+run*.50+UP*(.44+.26*rng.random())
            end=origin+run+UP*(.78+.67*rng.random())
            near.stem([origin,mid,end],[rad*.52,rad*.33,.013],5,wood)
            for n in range(4):
                az=a+(n-1.48)*.77+rng.uniform(-.4,.4)+k*.28
                d=direction(az);lateral=direction(az+math.pi/2)
                anchor=mid*(.38 if n%2==0 else .05)+end*(.62 if n%2==0 else .95)
                length=rng.uniform(.68,1.30)*(1-.14*u)
                apex=anchor+d*length+UP*rng.uniform(.17,.73)
                shoot=apex-anchor
                tone=min(4,max(0,round(1.6+1.25*u+rng.uniform(-1.4,1.2))))
                near.stem([anchor,apex],[.022,.007],3,BARK[2])
                # Individually separated foliage emerges on opposite sides of
                # the twig. Blade size represents a small summer leaf cluster.
                for pair in range(5):
                    t=.07+pair*.205;scale=(.96+.17*math.sin(t*math.pi))*leaf_rng.uniform(.81,1.17)
                    for sign in (-1,1):
                        start=anchor+shoot*(t+(.046 if sign<0 else 0))
                        leaf_dir=d*leaf_rng.uniform(.14,.35)+lateral*(sign*leaf_rng.uniform(.29,.53))
                        leaf_dir+=UP*leaf_rng.uniform(-.20,.22)
                        leaf_dir*=scale
                        cross=norm(np.cross(UP+lateral*leaf_rng.uniform(-.74,.74),leaf_dir))
                        color=tones[min(4,max(0,tone+leaf_rng.choice((-1,0,0,0,1))))]
                        near.leaf(start,leaf_dir,cross,leaf_rng.uniform(.12,.176)*scale,color)
                # Keep middle-distance silhouettes finely divided by replacing
                # each twig's ten leaves with independent smaller leaf bunches.
                # A broad polygon across several twigs creates obvious flat plates.
                across=norm(np.cross(UP,shoot))
                for leaf in range(1 if n==1 else 2):
                    sign=(-1,1)[(leaf+n)%2]
                    start=anchor+shoot*(.26 if leaf==0 else .67)+UP*(.065*sign)
                    blade=shoot*.57+across*(.31*sign)+UP*(.112*sign)
                    width=.18 if n%2 else .23
                    far.leaf(start,blade,norm(across+UP*sign*.55),width,tones[min(4,tone+leaf)])
                if n in (0,3) and fork!=1:
                    # Only used when a crown projects to a few pixels. The two
                    # small blades per shoot share no polygon across the canopy.
                    ax=shoot*1.07+across*((.39 if n else -.44))
                    sky.leaf(anchor+shoot*.12,ax,norm(across+UP*.46),.40,tones[tone])
    points=np.array(near.verts+far.verts+sky.verts);horizontal=np.linalg.norm(points[:,:2],axis=1).max();height=points[:,2].max()
    for mesh in (near,far,sky):
        mesh.verts=np.array(mesh.verts)/np.array([horizontal,horizontal,height]);mesh.faces=np.array(mesh.faces,dtype=np.int32)
    return near,far,sky

def write_library(path):
    meshes=[m for i in range(3) for m in prototypes(i)]
    data=bytearray();doc=dict(asset={"version":"2.0","generator":"UCA Campus Atlas · branching broadleaf library"},
        buffers=[{}],bufferViews=[],accessors=[],meshes=[],nodes=[],scenes=[{"nodes":list(range(9))}],scene=0,
        materials=[{"name":"Matte bark and folded foliage","doubleSided":True,"pbrMetallicRoughness":{"metallicFactor":0,"roughnessFactor":1}}])
    def accessor(a,kind,comp,target,limits=False,normalized=False):
        data.extend(bytes((-len(data))%4));start=len(data);data.extend(np.ascontiguousarray(a).tobytes())
        ix=len(doc["bufferViews"]);doc["bufferViews"].append(dict(buffer=0,byteOffset=start,byteLength=len(data)-start,target=target))
        ac=dict(bufferView=ix,componentType=comp,count=len(a),type=kind)
        if limits:ac.update(min=a.min(0).tolist(),max=a.max(0).tolist())
        if normalized:ac["normalized"]=True
        doc["accessors"].append(ac);return len(doc["accessors"])-1
    colors={}
    for i,mesh in enumerate(meshes):
        verts=mesh.verts[:,[0,2,1]].copy();verts[:,2]*=-1
        # Store shared corners with outward surface normals for consistent
        # two-sided lighting on inclined and folded leaves.
        f=mesh.faces;abc=verts[f];n=np.cross(abc[:,1]-abc[:,0],abc[:,2]-abc[:,0])
        smooth=np.zeros_like(verts)
        for col in range(3):np.add.at(smooth,f[:,col],n)
        smooth/=np.maximum(1.e-10,np.linalg.norm(smooth,axis=1)[:,None])
        for c in set(mesh.colors):
            rgb=np.array([int(c[j:j+2],16)/255 for j in (1,3,5)])
            linear=np.where(rgb<.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
            colors[c]=np.round(np.r_[linear,1]*255).astype(np.uint8)
        attrs={"POSITION":accessor(verts.astype("<f4"),"VEC3",5126,34962,True),
               "NORMAL":accessor(smooth.astype("<f4"),"VEC3",5126,34962),
               "COLOR_0":accessor(np.array([colors[c] for c in mesh.colors]),"VEC4",5121,34962,normalized=True)}
        indices=accessor(f.ravel().astype("<u2"),"SCALAR",5123,34963)
        name=NAMES[i//3]+(" · near"," · mid"," · distant")[i%3]
        doc["meshes"].append(dict(name=name,primitives=[dict(attributes=attrs,indices=indices,material=0)]))
        doc["nodes"].append(dict(mesh=i,name=name))
    data.extend(bytes((-len(data))%4));doc["buffers"][0]["byteLength"]=len(data)
    header=json.dumps(doc,separators=(",",":")).encode();header+=b" "*((-len(header))%4)
    path.write_bytes(struct.pack("<4sII",b"glTF",2,28+len(header)+len(data))+struct.pack("<I4s",len(header),b"JSON")+header+
                    struct.pack("<I4s",len(data),b"BIN\0")+data)
    return [len(mesh.faces) for mesh in meshes]


def form_of(height: float, crown_radius: float) -> int:
    """Crown form from LiDAR proportions: wide flat crowns spread, narrow tall ones are upright."""
    r = crown_radius / max(height, 1e-6)
    return 0 if r >= 0.42 else 2 if r < 0.28 else 1


if __name__ == "__main__":
    import sys
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("trees.glb")
    print(write_library(out), out.stat().st_size)
