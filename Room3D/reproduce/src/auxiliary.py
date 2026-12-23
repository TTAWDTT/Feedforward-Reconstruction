"""Full-data optional presentation path, isolated from the official pair."""
from capture import CACHE,read
from evaluate import RUNS
import numpy as np,sys
if __name__=='__main__':
    import forward
    import volume
    from paint import paint
    from extra_fusion import run
    import gc
    import torch
    model=forward.build_model()
    p=CACHE/'survey/lidar_poses.json'
    ids=forward.SETS['mid']
    forward.infer(model,'d20',ids,504,'clean',str(p))
    del model
    gc.collect()
    torch.cuda.empty_cache()
    poses=read(p)
    cam=np.stack([poses[q['name']] for q in read(RUNS/'d20/run.json')['views']])
    volume.fuse('d20',step=.012,poses=cam,suffix='_survey')
    paint(.011,'all_colors')
    run()
