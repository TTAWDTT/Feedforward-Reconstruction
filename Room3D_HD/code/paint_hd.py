from prep import *
import torch
from torch.nn.functional import max_pool2d
def T(x):return torch.as_tensor(x,dtype=torch.float32,device='cuda')
def mask(i,w,h):
    row=read(D/'views.json')[i]
    a,b=row['key'].split('/')
    if a=='vertical_trim':
        from edge_mask import exclude
        return (~exclude(b,w,h,6)).astype('f')
    cut={89:.70,97:.77,108:.64,113:.69,114:.68,115:.73,116:.74,118:.76,119:.73,123:.80,127:.65,128:.68,129:.8,130:.62,131:.69,132:.74,133:.70,141:.64,142:.82,147:.75,148:.75,151:.76,152:.78,155:.71,158:.76,159:.75,163:.7}
    a=np.ones((h,w),'f')
    a[int(cut.get(i,.93 if i<174 else .99)*h):]=0
    return a
def seeds(s):
    x=s[:,:3]
    a=(x[:,0]>.12)&(x[:,0]<3.66)&(x[:,1]>.15)&(x[:,1]<8.15)&(x[:,2]>.066)&(x[:,2]<2.5)
    ii=[]
    for sel,step in [(a,.021),(~a,.038)]:
        ids=np.where(sel)[0]
        ix=np.unique(voxel(x[ids],step),return_index=True)[1]
        ii.append(ids[ix])
    ids=np.concatenate(ii)
    return ids
def paint(s,views,depth=False,aff=None):
    xyz=T(s[:,:3]);norm=T(s[:,3:6])
    n=len(s)
    total=torch.zeros((n,4),device='cuda')
    best=torch.zeros((n,4),device='cuda')
    if depth:(D/'depth').mkdir(exist_ok=True)
    for j,r in enumerate(views):
        cam=T(r['cam'])
        R=cam[:3,:3];o=cam[:3,3]
        p=(xyz-o)@R
        z=p[:,2]
        good=(z>.32)&(p[:,0].abs()<1.212*z)&(p[:,1].abs()<.905*z)
        idx=good.nonzero().flatten()
        if not len(idx):continue
        size=840 if depth else (1120 if aff is not None else 560)
        pix=(((p[idx,:2]/z[idx,None])*.4121682+T([.5,.375]))*size).long()
        ids=pix[:,0]+size*pix[:,1];d=z[idx]
        m=torch.full((size*size*3//4,),90.,device='cuda')
        m.scatter_reduce_(0,ids,d,reduce='amin')
        def minp(a,k):return -max_pool2d(-a.view(1,1,size*3//4,size),k,stride=1,padding=k//2).view(-1)
        near=minp(m,5)
        if depth:
            zz=torch.where(m<80,m,near)
            np.save(D/'depth'/('%03d.npy'%j),torch.where(zz<80,zz,0).view(size*3//4,size).half().cpu().numpy())
        residual=d-near[ids]
        v=mask(j,size,size*3//4)
        valid=(residual<.055+.008*d)&(T(v).ravel()[ids]>0)
        idx=idx[valid];pix=pix[valid];d=d[valid]
        inc=abs(((xyz[idx]-o)*norm[idx]).sum(1))/torch.linalg.vector_norm(xyz[idx]-o,dim=1)
        score=(.25+.75*inc)/(1+.25*d)**2/(1+r['gyro']*.8)
        score*=1/(1+((pix[:,0]/size-.5)**2+(pix[:,1]/size-.375)**2)*2.)
        score*=1/(1+(residual[valid]/.04)**2)
        col=T(cv2.resize(img(r['key']),(size,size*3//4),interpolation=cv2.INTER_AREA)[:,:,::-1].copy())[pix[:,1],pix[:,0]]
        if aff is not None:
            col=((col-aff[j,3:]*255)*(-aff[j,:3]).exp()).clamp(0,255)
        w=score**2.2
        total[idx]+=torch.cat([col*w[:,None],w[:,None]],1)
        better=score>best[idx,3]
        best[idx[better]]=torch.cat([col[better],score[better,None]],1)
        if j%40==0:print('paint',j,n,flush=True)
    rgb=total[:,:3]/total[:,3:4].clamp_min(.000001)
    return (.67*rgb+.33*best[:,:3]).cpu().numpy(),(best[:,3]>0).cpu().numpy()
def run():
    s=np.load(D/'surface.npy')
    ids=seeds(s)
    np.save(D/'ids.npy',ids)
    v=read(D/'views.json')
    c,ok=paint(s[ids],v,True)
    print('seeds',len(ids),ok.mean())
    np.savez(D/'seed.npz',geo=s[ids[ok]],rgb=c[ok],indices=ids[ok])
if __name__=='__main__':run()
