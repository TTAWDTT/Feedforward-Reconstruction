from pathlib import Path
import os,sys,cv2,time
import numpy as np
from capture import CACHE,read,save
from coverage3d import plan
from poses import roompose
from geometry import central
from odometry import voxel
from scipy.spatial import cKDTree
D=Path(os.environ.get('PLUS','work/plus'))
P=Path(os.environ.get('PROD','outputs/RoomPlus'))
H=CACHE/'survey'
F=Path(os.environ.get('HOLD','outputs/Room3D/reproduce/data/holdout'))
def held():
    a,b=plan()
    assert a==read(F/'dev.json')['indices'] and b==read(F/'test.json')['indices']
    return set(a+b)
def views():
    meta=[]
    for group in ('pool','front','rear','vertical_up','vertical_trim'):
        for i,r in enumerate(read(CACHE/group/'views.json')):
            cam=roompose(r['i'],r['stream'],np.array(r['V']))
            meta.append(dict(key=group+'/'+r['name'],index=r['i'],lens=r['stream'],gyro=r['gyro_rad_s'],cam=cam))
    assert not set(row['index'] for row in meta)&held()
    save(D/'views.json',meta)
    print('views',len(meta),len(set(r['index'] for r in meta)))
def img(key):
    g,k=key.split('/')
    return cv2.imread(str(CACHE/g/'rgb'/(k+'.png')))
def sample():
    m=read(D/'views.json')
    for n in range(0,len(m),36):
        b=[]
        for i,row in enumerate(m[n:n+36]):
            a=cv2.resize(img(row['key']),(180,135))
            cv2.putText(a,str(n+i),(2,14),0,.46,(20,220,255),1,16)
            b.append(a)
        while len(b)%6:b.append(np.zeros_like(b[0]))
        cv2.imwrite(str(D/f'contact{n}.jpg'),np.vstack([np.hstack(b[j:j+6]) for j in range(0,len(b),6)]))
def scan():
    table=np.load(H/'hits.npy',mmap_mode='r')
    times=sorted(central(105440,t) for t in held())
    chunks=[]
    for j in range(0,len(table),500000):
        rows=table[j:j+500000]
        t=rows[:,4]
        time=np.r_[-100,times,1000];ix=np.searchsorted(time,t)
        ok=np.minimum(t-time[ix-1],time[ix]-t)>.24
        chunks.append(rows[ok].copy())
    x=np.concatenate(chunks);del chunks
    print('returns after time exclusion',len(x),flush=True)
    h=voxel(x[:,:3],.009)
    _,inv,n=np.unique(h,return_inverse=True,return_counts=True)
    del h
    y=np.column_stack([np.bincount(inv,weights=b)/n for b in x[:,:3].T]).astype('f')
    lo=np.full(len(n),1e4,'f');hi=np.zeros_like(lo)
    np.minimum.at(lo,inv,x[:,4]);np.maximum.at(hi,inv,x[:,4])
    del x,inv
    tree=cKDTree(y)
    out=[]
    for j in range(0,len(y),95000):
        a=y[j:j+95000]
        d,k=tree.query(a,k=13,workers=5)
        spread=hi[k].max(1)-lo[k].min(1)
        valid=(d[:,-1]<.061)&(spread>.62)&(n[k].sum(1)>=17)
        nb=y[k[valid]];c=nb.mean(1);delta=nb-c[:,None]
        eig,vec=np.linalg.eigh(delta.transpose(0,2,1)@delta)
        normal=vec[:,:,0];ok=eig[:,0]<.24*eig[:,1]
        q=a[valid].copy()
        dist=np.einsum('ij,ij->i',c-q,normal)
        q[ok]+=(.7*dist[ok])[:,None]*normal[ok]
        out.append(np.c_[q,normal,ok,n[k[valid,0]],d[valid,6]].astype('f'))
    v=np.vstack(out)
    print('geometry',v.shape,flush=True)
    np.save(D/'surface.npy',v)
if __name__=='__main__':
    for mode in sys.argv[1:]:globals()[mode]()
