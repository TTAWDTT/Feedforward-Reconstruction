"""RGB point-cloud export in predicted coordinates with optional cross-view filtering."""
from render import *
from geometry import raygrid,perspective
from odometry import voxel
from evaluate import RUNS,read,save
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
import sys
def downsample(x,c,size=.015):
    if not size:return x,c
    _,idx,n=np.unique(voxel(x,size),return_inverse=True,return_counts=True)
    def agg(y):return np.stack([np.bincount(idx,weights=b)/n for b in y.T],axis=1)
    return agg(x).astype('f'),np.rint(agg(c)).astype('u1')
def pointset(name,minviews=1,confq=12,step=.014,poses=None,z=None):
    d=RUNS/name;r=read(d/'run.json')
    a=np.load(d/'result.npz')
    rgb=a['rgb'];width=r['width'];height=r['height']
    if z is None:z=a['depth_z']
    if poses is None:poses=a['camera_poses']
    ray=raygrid(width,height,a['K'])
    confidence=a['conf']
    valid=(a['non_ambiguous_mask']>.5)&(z>.24)&(z<13)
    pts=[];colors=[];counts=[]
    for i,m in enumerate(poses):
        zone=valid[i].copy()
        zone&=confidence[i]>=np.percentile(confidence[i],confq)
        k=np.ones((3,3),np.uint8)
        zone&=(cv2.dilate(z[i],k)-cv2.erode(z[i],k))<(.095*z[i]+.04)
        zone[:2]=False;zone[-2:]=False;zone[:,:2]=False;zone[:,-2:]=False
        y=ray[zone]*z[i][zone,None]
        x=y@m[:3,:3].T+m[:3,3];c=rgb[i][zone]
        n=np.zeros(len(x),int)
        if minviews>0:
            for j,pose in enumerate(poses):
                if i==j:continue
                p=(x-pose[:3,3])@pose[:3,:3]
                # known input intrinsics, not predictions
                u=p[:,:2]/np.maximum(p[:,2:],.1)*a['K'][0,0]+a['K'][:2,2]
                xx,yy=np.rint(u).astype(int).T
                qi=np.where((p[:,2]>.2)&(xx>=0)&(xx<width)&(yy>=0)&(yy<height))[0]
                diff=np.abs(p[qi,2]-z[j,yy[qi],xx[qi]])
                n[qi]+=(diff<(.04+.032*p[qi,2]))&valid[j,yy[qi],xx[qi]]
        use=n>=minviews
        counts.append([len(x),int(use.sum())])
        pts.append(x[use]);colors.append(c[use])
    xx,cc=downsample(np.vstack(pts),np.vstack(colors),step)
    if step:
        kd=cKDTree(xx)
        dist=kd.query(xx,k=[6],workers=4)[0][:,0]
        good=dist<max(.055,step*3.8)
        xx,cc=xx[good],cc[good]
    return xx,cc,counts
def export(name,minviews=1,confq=12,step=.014,suffix=''):
    d=RUNS/name
    x,c,n=pointset(name,minviews,confq,step)
    print(name,x.shape,np.percentile(x,[.5,99.5],axis=0),flush=True)
    ply(d/f'cloud{suffix}.ply',x,c)
    save(d/f'filter{suffix}.json',dict(minviews=minviews,confq=confq,voxel=step,per_view=n,count=len(x)))
if __name__=='__main__':
    for name in sys.argv[1:]:export(name)
