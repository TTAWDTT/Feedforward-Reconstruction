"""Optional finish for the expanded reconstruction, only on existing samples.
Normals, dominant planes and exposure come from the image-based reconstruction.
No measured room dimensions, scan, reference images or test points enter this step.
"""
from pathlib import Path
from scipy.spatial import cKDTree
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks
from capture import read,save
from render import loadply,ply
from odometry import voxel
from joint import bundle
from volume import retexture
import numpy as np,time,sys,cv2
def planes(x,strength=.72):
    step=.034
    idx,ii,nn=np.unique(voxel(x,step),return_inverse=True,return_counts=True)
    q=np.stack([np.bincount(ii,weights=z)/nn for z in x.T],axis=1)
    # Local normal and planarity from 20 neighbouring occupied cells.
    tree=cKDTree(q)
    dd,ids=tree.query(q,k=20,workers=5)
    a=q[ids];a-=a.mean(1,keepdims=True)
    eig,P=np.linalg.eigh(np.swapaxes(a,1,2)@a)
    norms=P[:,:,0]
    flat=(eig[:,0]<.045*eig[:,1])&(dd[:,-1]<.14)
    v=norms[flat]
    # Select two dominant approximately perpendicular normal directions.
    rng=np.random.default_rng(5312)
    cand=v[rng.choice(len(v),720,replace=False)]
    sample=v[rng.choice(len(v),9000,replace=False)]
    score=(abs(sample@cand.T)>.98).sum(0)
    u=cand[score.argmax()]
    b=cand[np.where(abs(cand@u)<.14,score,0).argmax()]
    base=np.stack([u,b,np.cross(u,b)],1)
    for _ in range(6):
        a,s,c=np.linalg.svd(base)
        basis=a@c
        for j,h in enumerate(basis.T):
            f=v[np.abs(v@h)>.985]
            t=np.linalg.eigh(f.T@f)[1][:,-1]
            base[:,j]=t*np.sign(h@t)
    a,s,c=np.linalg.svd(base)
    basis=a@c
    records=[];move=np.zeros_like(q)
    for j,h in enumerate(basis.T):
        prod=abs(norms@h)
        valid=flat&(prod>.96)
        d=q@h
        edges=np.arange(np.floor(d.min())-.1,np.ceil(d.max())+.1,.01)
        n=np.histogram(d[valid],bins=edges)[0]
        peaks=find_peaks(gaussian_filter1d(n.astype(float),2.8),distance=24,height=110)[0]
        for k in peaks:
            offset=edges[k]+.005
            # Bound local adjustments. Only major surfaces, no extrapolation across gaps.
            for w in (.07,.05,.035):
                zone=valid&(abs(d-offset)<w)
                if zone.sum()<800:break
                offset=np.median(d[zone])
            if zone.sum()<1350:continue
            dist=d-offset
            good=valid&(abs(dist)<.065)
            beta=strength*np.clip((.065-abs(dist[good]))/.034,0,1)*np.clip((prod[good]-.96)/.03,0,1)
            move[good]-=(beta*dist[good])[:,None]*h
            records.append(dict(n=h,offset_m=offset,mad_m=np.median(abs(dist[zone])),supported_cells=int(zone.sum())))
    print('planes',len(records),'cells',len(q),'moved',(np.linalg.norm(move,axis=1)>0).sum(),flush=True)
    # Interpolate the corrections on the observed surface to avoid seams at voxel edges.
    out=x.copy()
    for i in range(0,len(x),100000):
        y=x[i:i+100000];dist,ind=tree.query(y,k=5,workers=5)
        w=1/(.00025+dist**2);w/=w.sum(1,keepdims=True)
        out[i:i+len(y)]+=np.einsum('ij,ijk->ik',w,move[ind]).astype('f')
    print('max displacement',np.linalg.norm(out-x,axis=1).max(),flush=True)
    return out,records

def exposure(x,z,wt,cam,K,images):
    # One gain per original physical shot, shared by its three crops.
    q=x[::40];n=len(q)
    Y=np.zeros((n,32),'f');wtot=np.zeros_like(Y)
    for j,g in enumerate(cam):
        y=np.einsum('ij,jk->ik',q-g[:3,3],g[:3,:3],optimize=False)
        ii=np.nonzero(y[:,2]>.4)[0]
        p=y[ii];dep=p[:,2]
        uv=p[:,:2]/dep[:,None]*np.diag(K)[:2]+K[:2,2]
        u,v=np.rint(uv).astype(int).T
        ok=(u>3)&(u<500)&(v>3)&(v<374)
        u=u[ok];v=v[ok];dep=dep[ok];pp=ii[ok]
        d=abs(dep-z[j,v,u])
        w=wt[j,v,u]/(1+(d/(.02+.008*dep))**2)
        keep=(w>.08)&(d<.08)
        uv=((uv[ok][keep]+.5)*(1120./504)).astype(int);pp=pp[keep];w=w[keep]
        y=images[j,uv[:,1],uv[:,0]].astype('f').mean(1)
        w[(y<31)|(y>236)]=0
        Y[pp,j%32]+=w*np.log(np.maximum(y,1))
        wtot[pp,j%32]+=w
    Y=Y/np.maximum(wtot,1.e-6)
    W=np.minimum(wtot,1.).astype('d')
    good=(W>0).sum(1)>1
    W=W[good];Y=Y[good].astype('d')
    g=np.zeros(32)
    for _ in range(5):
        val=Y+g
        lo=(W*val).sum(1)/np.maximum(W.sum(1),1.e-8)
        w=W/(1+((val-lo[:,None])/.12)**2)
        s=w.sum(1)
        normal=np.diag(w.sum(0)+150)-w.T@(w/s[:,None])
        rhs=w.T@((Y*w).sum(1)/s)-(w*Y).sum(0)
        g=np.linalg.solve(normal,rhs)
    return np.exp(np.clip(g,-.29,.29)).astype('f')
def tone(c,ref):
    # Anchor the upper quartile of the reconstructed colours to the original
    # input photos. A piecewise linear shoulder preserves 255 without clipping.
    im=float(np.percentile(ref.mean(-1),75))
    scene=float(np.percentile(c.mean(-1),75))
    pivot=np.clip(im,scene*.94,min(scene*1.12,249))
    lut=np.rint(np.interp(np.arange(256),[0.,scene,255.],[0.,pivot,255.])).astype('u1')
    return lut[c],dict(input_p75=im,source_p75=scene,target=pivot)
def denoise(x,c):
    # Colour-only bilateral filtering. Millimetres and points never change here.
    tree=cKDTree(x);cols=[]
    for i in range(0,len(x),90000):
        d,ind=tree.query(x[i:i+90000],k=15,workers=5)
        y=c[ind].astype('f')
        w=(np.exp(-(d/.017)**2)/(1.+np.sum((y-y[:,:1])**2,axis=-1)/1950.)).astype('f')
        v=np.einsum('ij,ijk->ik',w,y)/w.sum(1,keepdims=True)
        cols.append(np.rint(.1*y[:,0]+.9*v).astype('u1'))
    return np.vstack(cols)
def process(src,root,dst,move=True,correct=True,hinted=False,gain_power=.72,finish=False,masked=False):
    t=time.time()
    T=np.array(read(Path(root)/'evidence/placement.json')['b20']['rigid'],'f')
    p,c=loadply(src)
    # Match the uncontracted product used by the reference float32 replay.
    x=np.einsum('ij,jk->ik',p-T[:3,3],T[:3,:3],optimize=False)
    if move:
        x,records=planes(x)
    else:records=[]
    print('geometry',round(time.time()-t,2),flush=True)
    z,wt,cam,K,rgb,sharp=bundle(True,hinted,masked)
    gain=exposure(x,z,wt,cam,K,rgb) if correct else np.ones(32,'f')
    gain=gain**gain_power
    print('gains',np.percentile(gain,[0,25,50,75,100]),flush=True)
    for j,g in enumerate(gain):
        lut=np.clip(np.rint(np.arange(256)*g),0,255).astype('u1')
        for k in range(j,96,32):rgb[k]=cv2.LUT(rgb[k],lut)
    # Reproject onto the observed surface. Keep prior colour for borderline silhouettes.
    color,count=retexture(x,z,wt,cam,K,rgb,.125,sharp)
    valid=count>0
    c[valid]=color[valid]
    y=np.einsum('ij,kj->ik',x,T[:3,:3],optimize=False)+T[:3,3] if move else p
    more={}
    if finish:
        c=denoise(y,c)
        c,more=tone(c,rgb_original())
    ply(dst,y,c)
    save(Path(dst).with_suffix('.json'),dict(vertices=len(y),planes=records,retextured=int(valid.sum()),exposure=gain,tone=more))
    print('saved',len(y),'sec',round(time.time()-t,2),flush=True)
def rgb_original():
    from evaluate import RUNS
    with np.load(RUNS/'b20/result.npz') as data:return data['rgb']
if __name__=='__main__':
    process(*sys.argv[1:4],move='--no-move' not in sys.argv,correct='--no-exposure' not in sys.argv,
        hinted='--hint' in sys.argv,finish='--finish' in sys.argv,gain_power=1. if '--full' in sys.argv else .72,
        masked='--masked' in sys.argv)
