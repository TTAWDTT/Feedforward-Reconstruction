from prep import *
from render import ply,loadply
def build():
    a=np.load(D/'scanRGB.npz')
    s=np.load(D/'surface.npy')[a['ok']]
    x=s[:,:3];c=a['c'][a['ok']]
    y,rgb=loadply(P/'HD_840.ply')
    tree=cKDTree(x)
    ds,i=tree.query(y,workers=5)
    # Reject secondary layers behind and in front of the observed surface.
    normal_error=abs(np.einsum('ij,ij->i',y-x[i],s[i,3:6]))
    valid=(normal_error<.010)&(ds>.019)&(ds<.076)&(s[i,6]>.5)
    # No surface extrapolation through glass or poorly supported furniture.
    q=y[valid];r=rgb[valid]
    ix=np.unique(voxel(q,.012),return_index=True)[1]
    print('retained HD',len(ix),'scan',len(x),flush=True)
    ply(P/'HD_detail.ply',np.vstack([x,q[ix]]),np.vstack([c,r[ix]]))
if __name__=='__main__':build()
