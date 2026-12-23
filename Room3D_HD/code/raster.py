"""Torch projection + custom tile rasterizer. CUDA contiguous arrays only."""
from pathlib import Path
import ctypes as C
import numpy as np
import torch
dll=C.CDLL(str(Path(__file__).resolve().with_name('splat.dll')))
def call(fn,n,w,h,*args):
    pointers=[C.c_void_p(v.data_ptr()) if v is not None else None for v in args]
    code=fn(n,w,h,*pointers,C.c_void_p(torch.cuda.current_stream().cuda_stream))
    if code:raise RuntimeError('CUDA error %d'%code)
class Raster(torch.autograd.Function):
    @staticmethod
    def forward(ctx,g,w,h):
        assert g.is_cuda and g.is_contiguous() and g.dtype==torch.float32 and g.shape[1]==10
        n=len(g)
        counts=torch.empty(n,device=g.device,dtype=torch.int32)
        call(dll.bins,n,w,h,g,counts,None,None)
        offset=torch.cumsum(counts,0,dtype=torch.int32)
        m=int(offset[-1]) if n else 0
        assert 0<=m<25000000
        keys=torch.empty(m,device=g.device,dtype=torch.int64)
        ids=torch.empty(m,device=g.device,dtype=torch.int32)
        if m:call(dll.bins,n,w,h,g,offset,keys,ids)
        keys,perm=keys.sort()
        ids=ids[perm]
        span=torch.zeros((((w+15)//16)*((h+15)//16),2),dtype=torch.int32,device=g.device)
        out=torch.empty((h,w,4),device=g.device,dtype=g.dtype)
        call(dll.mix,m,w,h,g,keys,ids,span,out,None,None)
        ctx.save_for_backward(g,ids,span,out)
        return out
    @staticmethod
    def backward(ctx,grad):
        g,ids,span,out=ctx.saved_tensors
        h,w,_=out.shape
        dg=torch.zeros_like(g)
        call(dll.mix,len(ids),w,h,g,None,ids,span,out,grad.contiguous(),dg)
        return dg,None,None
def Rquat(q):
    w,x,y,z=torch.nn.functional.normalize(q,dim=-1).unbind(-1)
    a=2*x;b=2*y;c=2*z
    return torch.stack((1-b*y-c*z,a*y-c*w,a*z+b*w,a*y+c*w,1-a*x-c*z,b*z-a*w,a*z-b*w,b*z+a*w,1-a*x-b*y),-1).reshape(-1,3,3)
def splat(params,cam,w,h,f,blur=.25,debug=False):
    xyz,logs,quat,opacity,rgb=params[:5]
    R=cam[:3,:3]
    p=(xyz-cam[:3,3])@R
    with torch.no_grad():
        d=p[:,2];id=torch.where((d>.18)&(p[:,0].abs()<d*(.5*w/f)+.14)&(p[:,1].abs()<d*(.5*h/f)+.14))[0]
    x,y,z=p[id].unbind(-1)
    k=f/z
    L=(R.T@Rquat(quat[id]))*logs[id,None,:].exp()
    a=(L[:,0]-L[:,2]*(x/z)[:,None])*k[:,None]
    b=(L[:,1]-L[:,2]*(y/z)[:,None])*k[:,None]
    xx=(a*a).sum(-1)+blur;xy=(a*b).sum(-1);yy=(b*b).sum(-1)+blur
    inv=1./(xx*yy-xy*xy).clamp_min(.00001)
    color=rgb[id]
    if len(params)>5:
        direction=torch.nn.functional.normalize((xyz[id]-cam[:3,3]).detach(),dim=-1)
        color=color+(params[5][id]*direction[:,None]).sum(-1)
    g=torch.cat((torch.stack([x*k+(w-1)/2,y*k+(h-1)/2,yy*inv,-xy*inv,xx*inv,opacity[id].sigmoid()*.995],1),color,z[:,None]),1)
    if debug:g.retain_grad()
    return Raster.apply(g,w,h),id,g
def test():
    g=torch.tensor([[14.4,15.3,.5,.1,.4,.5,.3,.7,.8,1.3],[15.2,15.1,.3,-.04,.38,.73,.95,.64,.22,1.5]],device='cuda',requires_grad=True)
    out=Raster.apply(g,32,32)
    y,x=torch.meshgrid(torch.arange(32,device='cuda'),torch.arange(32,device='cuda'),indexing='ij')
    ref=0;tr=1
    for q in g:
        u,v,a,b,c,o=q[:6];dx=x-u;dy=y-v
        wt=o*torch.exp(-.5*(a*dx**2+2*b*dx*dy+c*dy**2))
        wt=torch.where(wt>=.0039215686,wt,0.)
        ref=ref+(tr*wt)[:,:,None]*q[6:]
        tr=tr*(1-wt)
    torch.manual_seed(15)
    up=torch.randn_like(ref)
    err=(ref-out).abs().max().item()
    dr=torch.autograd.grad(ref,g,up)[0];dg=torch.autograd.grad(out,g,up)[0]
    print('forward',err,'backward',float((dr-dg).abs().max()))
    torch.testing.assert_close(ref,out,rtol=1e-5,atol=1e-5)
    torch.testing.assert_close(dr,dg,rtol=5e-5,atol=5e-5)
if __name__=='__main__':test()
