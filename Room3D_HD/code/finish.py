"""Multi-scale agreement gate, fused colour and detail sampling."""
from train import *
from render import ply,loadply
def run():
    a,c=loadply(P/'HD_mls.ply')
    b,v=loadply(P/'HD_840.ply')
    # Retain only new fine samples close to a reliable surface but not on top of existing points.
    tree=cKDTree(a)
    d,i=tree.query(b,workers=5)
    ok=(d>.005)&(d<.013)
    bb=b[ok];vv=v[ok];del b,v
    dist,idx=tree.query(bb,k=8,workers=5)
    near=a[idx];ctr=near.mean(1)
    delta=near-ctr[:,None]
    e,vec=np.linalg.eigh(delta.transpose(0,2,1)@delta)
    norm=vec[:,:,0];off=np.einsum('ij,ij->i',ctr-bb,norm)
    valid=(e[:,0]<.16*e[:,1])&(abs(off)<.006)&(dist[:,-1]<.028)
    xx=bb[valid]+(.88*off[valid])[:,None]*norm[valid]
    cc=.72*c[idx[valid,0]]+.28*vv[valid]
    print('fine',len(xx),flush=True)
    x=np.vstack([a,xx]);c=np.vstack([c,cc]).astype('f')
    # Transfer the learned diffuse colour, without moving geometry.
    params=load('g3')[0]
    mu,logs,q,op,base=[z.cpu().numpy() for z in params[:5]]
    mat=Rquat(params[2]).cpu().numpy()
    tree=cKDTree(mu)
    for j in range(0,len(x),50000):
        p=x[j:j+50000];ds,ix=tree.query(p,k=18,workers=5)
        diff=np.einsum('nki,nkij->nkj',p[:,None]-mu[ix],mat[ix])
        m=np.exp(logs[ix])
        w=np.exp(-.5*np.sum(diff**2/(m*m+.000034),axis=2))/(1.+np.exp(-op[ix]))
        num=w.sum(1)
        val=(np.einsum('nk,nki->ni',w,base[ix])/np.maximum(num[:,None],.00001))*255
        alpha=(.78*num/(num+.16))[:,None]
        c[j:j+len(p)]=(1.-alpha)*c[j:j+len(p)]+alpha*val
    ply(P/'HD_final.ply',x,np.rint(c))
    print('finished',len(x))
if __name__=='__main__':run()
