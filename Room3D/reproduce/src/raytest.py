"""Supplemental visibility test. Neither fit nor align to the reference.
Capture a separate set of sparse Z maps in the cameras excluded from model inputs.
Count missing pixels as misses, and keep a common-return mask for error magnitude.
"""
from pathlib import Path
import csv
import numpy as np
from capture import read,save
from views import sparse,raster
from odometry import voxel
from coverage3d import score,tabulate
from repeat_check import subset

def capture_test(folder):
    folder=Path(folder)
    cams=read(folder/'test_camera.json')
    maps=[]
    for q in cams:
        a=sparse(105440,q['index'],q['stream'],np.asarray(q['V']),1120,840,101)
        maps.append(raster(a,504,378))
    np.savez_compressed(folder/'test_ranges.npz',depth=np.stack(maps))
    print('Reserved ranges',len(maps),sum(np.count_nonzero(x) for x in maps),flush=True)

def density_check(ref,clouds):
    results={}
    for k,(x,c) in clouds.items():
        ids,ii,nn=np.unique(voxel(x,.03),return_inverse=True,return_counts=True)
        centroids=np.stack([np.bincount(ii,weights=z)/nn for z in x.T],axis=1)
        dist=score(ref,centroids)
        results[k]=dict(vertices=len(centroids),**tabulate(ref,dist))
    return dict(grid_m=.03,aggregation='one centroid per occupied world cell',results=results)

def summarize(delta,common):
    v=np.isfinite(delta)
    a=abs(delta)
    return dict(n=len(v),hits=int(v.sum()),coverage=float(v.mean()),
                within_05=float((a<=.05).mean()),within_10=float((a<=.10).mean()),
                in_front_10=float(((delta<-.10)&v).mean()),behind_10=float(((delta>.10)&v).mean()),
                common=int(common.sum()),medae_m=float(np.median(a[common])),p90_m=float(np.quantile(a[common],.90)),
                mae_m=float(np.mean(a[common])))

class RayAudit:
    def __init__(self,folder,out,cams):
        self.folder=Path(folder);self.out=Path(out)
        self.obs=np.load(self.folder/'test_ranges.npz')['depth']
        self.cams=cams
        self.keep=set(subset(cams)[0])
        assert self.obs.shape==(58,378,504) and np.all(np.isfinite(self.obs))
        assert np.all((self.obs==0)|((self.obs>=.45)&(self.obs<=9)))
        self.err=[];self.common=[];self.rows=[]
    def add(self,i,rasters):
        assert i==len(self.err)
        obs=self.obs[i];valid=obs>0
        errors={k:v[valid]-obs[valid] for k,v in rasters.items()}
        for a in errors.values():a[a>1.e4]=np.inf
        common=np.logical_and.reduce([np.isfinite(v) for v in errors.values()])
        assert common.any() or not valid.any()
        self.err.append(errors);self.common.append(common)
        cam=self.cams[i]
        for k,v in errors.items():
            row=summarize(v,common) if len(v) else dict(n=0,hits=0,common=0)
            self.rows.append(dict(index=cam['index'],stream=cam['stream'],method=k,**row))
    def aggregate(self,ids):
        empty=[{k:self.cams[i][k] for k in ('index','stream')} for i in ids if len(self.common[i])==0]
        ids=[i for i in ids if len(self.common[i])>0]
        common=np.concatenate([self.common[i] for i in ids])
        results={}
        for k in self.err[0]:
            a=np.concatenate([self.err[i][k] for i in ids])
            r=summarize(a,common)
            assert abs(r['within_10']+r['in_front_10']+r['behind_10']-r['coverage'])<1.e-8
            mm=[self.rows[4*i+list(self.err[0]).index(k)] for i in ids]
            assert all(q['method']==k for q in mm)
            r['macro_medae_m']=np.mean([q['medae_m'] for q in mm])
            r['macro_within_10']=np.mean([q['within_10'] for q in mm])
            results[k]=r
        return dict(views=len(ids),empty=empty,results=results)
    def finish(self,clouds):
        assert len(self.cams)==len(self.err)
        all_views=self.aggregate(list(range(len(self.cams))))
        distinct=self.aggregate([i for i,c in enumerate(self.cams) if c['index'] in self.keep])
        save(self.out/'line_of_sight.json',dict(
            sample='105440, 29 time pairs held out from reconstruction. Descriptive follow-up, no retuning.',
            depth='Closest point splat Z minus nearest measured Z. Misses fail thresholds. Common hits only for magnitude errors. Pooled unless marked macro.',
            all_views=all_views,distinct_views=distinct))
        with open(self.out/'line_of_sight.csv','w',encoding='utf-8-sig',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(self.rows[0]));w.writeheader();w.writerows(self.rows)
        ref=np.load(self.folder/'test.npz')['xyz']
        save(self.out/'equal_grid.json',density_check(ref,clouds))
        for k,v in all_views['results'].items():
            print('ray check',k,v['n'],v['common'],[round(v[q],5) for q in ('within_05','within_10','medae_m','macro_medae_m')],flush=True)
def fixture():
    a=np.array([np.inf,.05,-.1,-.2,.14,.01])
    r=summarize(a,np.isfinite(a))
    assert r['common']==5 and r['within_05']==2/6 and r['within_10']==.5
    assert r['in_front_10']==1/6 and r['behind_10']==1/6
    assert r['medae_m']==.1

if __name__=='__main__':
    import sys
    fixture()
    capture_test(Path(sys.argv[1]))
