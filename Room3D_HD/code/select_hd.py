"""Retain corroborated sampling locations. Reject unsupported added layers."""
from prep import *
from render import ply,loadply
def run():
    m,o=loadply(P/'HD_mls.ply')
    p,c=loadply(P/'HD_final.ply')
    base=o[cKDTree(m).query(p,workers=5)[1]].astype('f')
    # combine only high-contrast texture changes; the diffuse field is noisy on low gradients
    delta=c.astype('f')-base
    weight=np.clip((np.linalg.norm(delta,axis=1)-17.)/120.,0.,.48)
    weight[(p[:,2]>2.65)|(p[:,2]<.12)]=0.
    c=np.rint(base+delta*weight[:,None])
    ply(P/'HD_metric.ply',p,c)
if __name__=='__main__':run()
