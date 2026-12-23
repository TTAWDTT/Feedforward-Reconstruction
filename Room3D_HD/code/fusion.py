"""Keep scan-supported detail and fuse only consistent observations at RGB-only gaps."""
from prep import *
from render import loadply,ply
def run():
    base=Path(os.environ.get('BASE','outputs/Room3D'))
    m,col=loadply(P/'HD_mls.ply')
    x,c=loadply(P/'HD_final.ply')
    a,h=loadply(base/'clouds/E_expanded.ply')
    b,v=loadply(P/'HD_840.ply')
    near=cKDTree(m)
    d,i=near.query(a,workers=5)
    keep=(d>.025)&(d<.55)
    a=a[keep];h=h[keep]
    d,i=cKDTree(b).query(a,workers=5)
    use=d<.032
    print('consistent candidates',use.sum(),flush=True)
    # Reject thin isolated clusters of unsupported predictions.
    a=a[use];h=h[use];b=b[i[use]];v=v[i[use]]
    dist=cKDTree(a).query(a,k=14,workers=5)[0][:,-1]
    take=dist<.027
    a=.56*a[take]+.44*b[take];h=.62*h[take]+.38*v[take]
    # Preserve smooth colours in flat areas. Keep Gaussian colour cues on texture.
    orig=col[near.query(x,workers=5)[1]].astype('f')
    w=np.clip((np.max(orig,1)-np.min(orig,1))/155+.13,.13,.54)
    w=np.where(x[:,2]>2.8,.08,w)
    cc=c*w[:,None]+orig*(1.-w[:,None])
    print('final',len(x),len(a))
    ply(P/'HD_consensus.ply',np.vstack([x,a]),np.rint(np.vstack([cc,h])))
if __name__=='__main__':run()
