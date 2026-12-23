"""Export without rescaling. Rigid placement only for presentation, using camera 0.
Use the compact stored transform (or derive it in the full pipeline).
"""
from quicklook import *
from scale import measure
import os
def clouds(dest,poses=None,scan=True):
    dest=Path(dest);clouds=dest/'clouds';evi=dest/'evidence'
    for f in [clouds,evi]:f.mkdir(exist_ok=True,parents=True)
    placements={};measured={}
    for name,label in [('a20','A_visual'),('b20','B_sparse')]:
        d=RUNS/name
        T=anchor(name) if not poses else np.array(read(poses)[name]['rigid'])
        assert abs(np.linalg.det(T[:3,:3])-1)<1e-5
        x,c=loadply(d/'cloud_fine.ply')
        B=T.astype('f')
        # Fixed multiply / accumulate order also on OpenBLAS builds.
        x=np.einsum('ij,kj->ik',x,B[:3,:3],optimize=False)+B[:3,3]
        places=read(d/'filter_fine.json')
        placements[name]=dict(rigid=T,vertices=len(x),filter=places,anchor='v00',scale=1.0)
        ply(clouds/(label+'.ply'),x,c)
        measured[label]=measure(x)
        print(label,len(x),measured[label]['spans_m'])
    if scan:
        r=np.load(CACHE/'survey/all_colors.npz')
        ok=r['valid'];x=r['xyz'][ok];c=r['color'][ok]
        ply(clouds/'R_scan.ply',x,c)
        measured['R_scan']=measure(x)
        placements['R_scan']=dict(vertices=len(x),source='All-scan registration with X5 colouring, auxiliary only')
        print('R_scan',len(x),measured['R_scan']['spans_m'])
    save(evi/'placement.json',placements);save(evi/'dimensions.json',measured)
if __name__=='__main__':
    clouds(sys.argv[1],sys.argv[2] if len(sys.argv)>2 else None,scan=len(sys.argv)<=2)
