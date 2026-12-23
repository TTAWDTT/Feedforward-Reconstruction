"""LiDAR overlay and alignment diagnostics for the X5 captures."""
from calibrate import *
@functools.lru_cache(None)
def calibration():
    return decode(np.array(read(data(104318)/'calibration.json')['z']))
def key(id,i,k,w=1024,h=768,fov=104,V=np.eye(3)):
    return global_shutter(id,i,k,w,h,fov,V)
def projection(id,i,k,w=1024,h=768,fov=104.,V=np.eye(3),half=.07,prior=False):
    R,C,t0=decode(np.zeros(10)) if prior else calibration()
    t=central(id,i)+t0
    a=segment(id,t,half)
    f=tr(id)
    b=np.round((a[:,4]-t)*1000).astype(int);step=np.arange(b.min(),b.max()+1)
    R0,c0=f(t);Rp,cp=f(t+step*.001);q=b-b.min()
    xyz=(np.einsum('ijk,ik->ij',Rp[q],a[:,:3])+cp[q]-c0)@R0
    p=(xyz-C[k])@R[k].T@V
    uv=perspective(p,Kmat(w,h,fov))
    ok=(p[:,2]>.25)&(uv[:,0]>=0)&(uv[:,0]<w-.5)&(uv[:,1]>=0)&(uv[:,1]<h-.5)
    return p[ok],uv[ok],a[ok]
def blend(im,p,uv,r=1,alpha=.83):
    cm=cv2.applyColorMap(np.clip(245-(p[:,2]-.35)*34,5,245).astype('uint8'),cv2.COLORMAP_TURBO)[:,0]
    order=np.argsort(-p[:,2]); dots=put(im,uv[order],cm[order],r)
    out=im.copy()
    mask=np.any(dots,axis=2)
    out[mask]=cv2.addWeighted(im,1-alpha,dots,alpha,0)[mask]
    return out
if __name__=='__main__':
    rows=[]
    for i,k in [(0,0),(0,1),(28,1),(44,0),(64,1),(108,0)]:
        id=105440;im=key(id,i,k,800,560,106)
        p,uv,a=projection(id,i,k,800,560,106,half=.06)
        print(i,k,len(p))
        rows.append(cv2.resize(blend(im,p,uv,1,.85),(600,420)))
    cv2.imwrite('work/over.jpg',np.vstack([np.hstack(rows[j:j+2]) for j in range(0,len(rows),2)]))
