from prep import *
from volume import integrate,prep,crossings,retexture
from render import ply,loadply
from views import raster,clean_sparse
from paint_hd import mask
def inputs():
    v=read(D/'views.json')[:110]
    cams=np.array([r['cam'] for r in v],'f')
    depth=np.zeros((110,630,840),'f');wt=np.zeros_like(depth);cnt=np.zeros(110)
    stats=[]
    for path in sorted((D/'runs').glob('micro840_*')):
        r=read(path/'run.json')
        g=np.load(path/'compact.npz');K=g['K']
        z=g['z'];ids=r['ids']
        residual=np.linalg.norm((cams[ids[0]]@g['cam'])[:,:3,3]-cams[ids,:3,3],axis=1)
        w=prep(z,g['ok'],g['conf'].astype('f'))
        for j,i in enumerate(ids):
            valid=w[j]*mask(i,840,630)
            s=1.
            m=r['views'][j]
            if m['depth_pixels']:
                sparse=clean_sparse(raster(np.load(CACHE/'pool/ranges'/(m['name']+'.npy')),840,630))
                ok=(sparse>0)&(valid>.1)
                if ok.sum()>50:s=float(np.clip(np.median(sparse[ok]/z[j][ok]),.96,1.04))
            stats.append(dict(view=i,group=path.name,n=m['depth_pixels'],correction=s,position_difference=float(residual[j])))
            score=np.median(valid[valid>0])/(1.+residual[j]*5)
            if score>cnt[i]:
                cnt[i]=score;depth[i]=z[j]*s;wt[i]=valid/(1+residual[j]*4)
    assert min(cnt)>0
    print('110 groups covered. camera residuals',np.percentile([r['position_difference'] for r in stats],[25,50,95,100]))
    save(D/'hd_views.json',stats)
    return v,cams,depth,wt,K
def build():
    v,cams,z,wt,K=inputs()
    step=.010
    org=np.array([-.06,-.06,-.06],'f')
    dims=np.array([389,883,405])
    t=time.time()
    vol=integrate(dims,org,step,z,wt,cams,K,.085,2)
    print('integrated',time.time()-t,flush=True)
    x=crossings(vol,org,step,35).astype('f');del vol
    print('crossings',x.shape,flush=True)
    rgb=np.stack([img(r['key'])[...,::-1] for r in v])
    sharp=np.array([1/(1+r['gyro']*.65) for r in v],'f')
    c,n=retexture(x,z,wt,cams,K,rgb,.08,sharp)
    ok=n>0
    print('HD',ok.sum(),time.time()-t,flush=True)
    ply(P/'HD_840.ply',x[ok],c[ok])
if __name__=='__main__':build()
