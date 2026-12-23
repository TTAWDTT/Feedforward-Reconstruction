from train import *
from paint_hd import paint
from render import ply,loadply
def color(base):
    _,aff,poses=load(base)
    del _
    v=read(D/'views.json')
    for j,r in enumerate(v):
        rot=Rquat(torch.cat([T([1]),poses[j,:3]*.5])[None])[0]
        cam=np.array(r['cam'])
        cam[:3,:3]=cam[:3,:3]@rot.cpu().numpy()
        cam[:3,3]+=poses[j,3:].cpu().numpy()
        r['cam']=cam
    s=np.load(D/'surface.npy')
    col,ok=paint(s,v,False,aff)
    print('painted',ok.sum(),flush=True)
    np.savez(D/'scanRGB.npz',c=col.astype('u1'),ok=ok)
def hybrid():
    a=np.load(D/'scanRGB.npz');s=np.load(D/'surface.npy')
    x=s[a['ok'],:3];c=a['c'][a['ok']]
    y,rgb=loadply(P/'HD_840.ply')
    ds=cKDTree(x).query(y,workers=4)[0]
    # fill only close to observed geometry and outside saturated scan cells
    keep=(ds>.019)&(ds<.068)
    print('added',keep.sum(),flush=True)
    ply(P/'HD_fused.ply',np.vstack([x,y[keep]]),np.vstack([c,rgb[keep]]))
if __name__=='__main__':
    if len(sys.argv)>1:color(sys.argv[1])
    hybrid()
