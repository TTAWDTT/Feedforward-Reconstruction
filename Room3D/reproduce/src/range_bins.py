"""Descriptive, pixel-weighted diagnostic. Bins are never used to choose models."""
from bench import *
def ranges(destination):
    obs=[];pred=[]
    names=['a20','b20']
    estimates=[np.load(ev.RUNS/n/'result.npz')['depth_z'] for n in names]
    s=ev.measure_run('a20','dev',True)['post_scale']
    for j,v in enumerate(read(ev.RUNS/'b20/run.json')['views']):
        if v['role']!='test':continue
        z=raster(np.load(ev.POOL/'ranges'/(v['name']+'.npy')),504,378)
        valid=z>0;obs.append(z[valid])
        x,y=[t[j][valid] for t in estimates]
        pred.append(np.stack([x,y,s*x]))
    z=np.concatenate(obs);p=np.hstack(pred)
    rows=[]
    for lo,hi in [(.45,2),(2,4),(4,9)]:
        in_bin=(z>=lo)&(z<hi)
        row={'lo_m':lo,'hi_m':hi,'pixels':int(in_bin.sum())}
        for key,y in zip('ABC',p):
            err=abs(y[in_bin]-z[in_bin])
            row[key+'_medae_cm']=float(np.median(err)*100)
            row[key+'_mae_cm']=float(np.mean(err)*100)
            row[key+'_above_20cm']=float(np.mean(err>.20))
        rows.append(row)
    csvsave(Path(destination)/'range_bins.csv',rows)
    print([(r['pixels'],*[round(r[q+'_medae_cm'],3) for q in 'ABC']) for r in rows])
if __name__=='__main__':ranges(sys.argv[1])
