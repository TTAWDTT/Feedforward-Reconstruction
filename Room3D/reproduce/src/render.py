"""Point-cloud rasterizer for this report. Finite circular splats, no mesh or hole synthesis."""
from pathlib import Path
import numpy as np,cv2
from numba import njit
from plyfile import PlyData,PlyElement
from capture import CACHE
cv2.setNumThreads(4)
def ply(path,x,rgb):
    assert len(x)==len(rgb) and np.isfinite(x).all()
    fields=[(a,'<f4') for a in ('x','y','z')]+[(a,'u1') for a in ('red','green','blue')]
    a=np.empty(len(x),dtype=fields)
    for j,n in enumerate(a.dtype.names):
        a[n]=x[:,j] if j<3 else np.clip(rgb[:,j-3],0,255).astype('u1')
    PlyData([PlyElement.describe(a,'vertex')],text=False,byte_order='<').write(str(path))
def loadply(path):
    x=PlyData.read(str(path))['vertex'].data
    return tuple(np.column_stack([x[k] for k in group]) for group in [('x','y','z'),('red','green','blue')])
def unit(x):return x/np.linalg.norm(x)
@njit
def splat(p,c,w,h,f,ortho,rad,bg):
    depth=np.full((h,w),np.float32(1e6))
    im=np.empty((h,w,3),np.uint8)
    for y in range(h):
        for x in range(w):
            for k in range(3):im[y,x,k]=bg[k]
    for i in range(len(p)):
        d=p[i,2]
        if d<.08:continue
        m=f if ortho else f/d
        u=p[i,0]*m+w*.5-.5;v=p[i,1]*m+h*.5-.5
        r=max(.84,min(rad*m,6.0))
        if u< -r or v< -r or u>=w+r or v>=h+r:continue
        for y in range(max(0,int(np.ceil(v-r))),min(h,int(np.floor(v+r))+1)):
            for x in range(max(0,int(np.ceil(u-r))),min(w,int(np.floor(u+r))+1)):
                if (x-u)**2+(y-v)**2<=r*r and d<depth[y,x]:
                    depth[y,x]=d
                    for k in range(3):im[y,x,k]=c[i,k]
    return im,depth
def render(x,c,eye,target,width=1200,height=800,fov=78.,ortho=None,up=(0,0,1),radius=.013,bg=(240,241,242),ss=2,edl=.26,mask=None,alpha=False):
    if mask is not None:x=x[mask];c=c[mask]
    z=unit(np.subtract(target,eye));right=unit(np.cross(z,up));down=np.cross(z,right)
    xyz=(x.astype('f')-np.array(eye,'f'))@np.stack((right,down,z),1).astype('f')
    f=width*ss/(ortho if ortho else 2*np.tan(np.deg2rad(fov/2)))
    rgb,depth=splat(xyz,c.astype('u1'),width*ss,height*ss,f,bool(ortho),radius,np.asarray(bg,np.uint8))
    ok=depth<1e5
    if edl>0:
        near=cv2.erode(depth,np.ones((3,3),'u1'))
        adj=np.minimum(.32,np.maximum(0,(depth-near)*2))
        adj[~ok]=0
        shade=cv2.GaussianBlur(adj,(0,0),1.25*ss)
        k=1-edl*np.minimum(1,adj*1.8+shade*4.0)
        k[~ok]=1.
        rgb=np.clip(rgb.astype('f')*k[...,None],0,255).astype('u1')
    out=rgb[:,:,::-1]
    if alpha:out=np.dstack([out,ok.astype('u1')*255])
    return cv2.resize(out,(width,height),interpolation=cv2.INTER_AREA)
def reference_views(x,c,path):
    # visibility cutaways, no points added
    scenes=[([.55,1.,1.72],[1.95,4,.94],96,None, (x[:,1]>.8)),
            ([3.25,4.07,1.75],[1.75,1.2,1.05],95,None,(x[:,1]<4.3)),
            ([1,5,1.7],[2.35,7.45,.93],93,None,x[:,1]>5.1),
            ([10,8,10],[1.9,4.,.66],58,10.1,(x[:,0]<3.6)&(x[:,1]<8.18)&(x[:,2]<2.1))]
    for j,(eye,tar,fov,ortho,mask) in enumerate(scenes):
        a=render(x,c,eye,tar,960,620,fov,ortho,radius=.016,mask=mask,bg=(24,32,42))
        cv2.imwrite(f'{path}{j}.jpg',a)
def test_render():
    p=np.array([[0.,1.,0],[0.,2.,0]],'f');c=np.array([[255,0,0],[0,0,255]],'u1')
    im=render(p,c,[0,0,0],[0,1,0],127,127,ss=1,edl=0)
    assert im[63,63].tolist()==[0,0,255]
if __name__=='__main__':
    test_render()
    r=np.load(CACHE/'survey/painted.npz')
    ok=r['valid']
    reference_views(r['xyz'][ok],r['color'][ok],'work/photo')
