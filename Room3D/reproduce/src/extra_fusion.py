"""Optional showcase. Run two closer passes with full-trajectory pose priors.
Only well-supported geometry outside the sweep is considered by showcase.py.
"""
import sys,os
from pathlib import Path
from capture import CACHE,read
import numpy as np
def run():
    import forward
    import volume
    model=forward.build_model()
    for region in ('rear','front'):
        dst=CACHE/region
        forward.POOL=volume.POOL=dst
        poses=read(dst/'survey.json')
        sequence=list(range(32))
        if not (forward.RUNS/region/'result.npz').exists():
            forward.infer(model,region,sequence,504,'clean',str(dst/'survey.json'))
        cam=np.stack([poses[r['name']] for r in read(dst/'views.json')])
        volume.fuse(region,step=.012,tau=.105,require=2,poses=cam,suffix='_survey')
if __name__=='__main__':run()
