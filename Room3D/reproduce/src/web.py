"""Build the single-file, local point-cloud atlas. No CDN, server or network calls."""
import io,sys,base64,json,zlib,os,csv,hashlib
from pathlib import Path
import numpy as np,cv2
from capture import read
from odometry import voxel
from scene import get,ROOT,DEST,FILE
from plates import FIG,POOL,cmap
from evaluate import RUNS
from views import raster,clean_sparse
def b64(d):return base64.b64encode(d).decode('ascii')
def photo(f,w=960,q=87):
    a=cv2.imread(str(f))
    im=cv2.resize(a,(w,round(w*a.shape[0]/a.shape[1])),interpolation=cv2.INTER_AREA)
    return 'data:image/jpeg;base64,'+b64(cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,q])[1])
def pack(code,spacing=.019):
    x,c=get(code)
    # Pick an actual point in each occupied display voxel, then sort and delta-code.
    h,i=np.unique(voxel(x,spacing),return_index=True)
    p=np.rint(x[i]*1000).astype('<i2')
    assert abs(p.astype(float)*.001-x[i]).max()<.000501
    dx=np.diff(p,axis=0,prepend=np.zeros((1,3),'<i2'))
    raw=dx.T.tobytes()+c[i].tobytes()
    data=b64(zlib.compress(raw,6))
    thumbs=[photo(FIG/'renders'/f'{code}_{j:02d}.jpg',660,81) for j in (0,1,4,6,7,12)]
    print(code,len(x),len(p),len(data),flush=True)
    original=ROOT/'clouds'/(FILE[code]+'.ply')
    with original.open('rb') as stream:digest=hashlib.file_digest(stream,'sha256').hexdigest()
    return dict(n=len(p),size=len(x),zip=data,thumbs=thumbs,original=original.name,bytes=original.stat().st_size,digest=digest)
def images():
    views=read(RUNS/'b20/run.json')['views']
    data=[]
    pred=[np.load(RUNS/n/'result.npz')['depth_z'] for n in ['a20','b20']]
    for j,v in enumerate(views):
        n=v['name']
        xyz=np.load(POOL/'ranges'/(n+'.npy'))[:,:3];xyz=xyz[np.argsort(-xyz[:,2])]
        dots=np.rint(xyz*[10,10,1000]).astype('<u2')
        z=raster(xyz,504,378)
        cy,cx=np.nonzero(z>0)
        supplied=(clean_sparse(z.copy())>0) if v['role']=='support' else np.zeros_like(z,dtype=bool)
        assert int(supplied.sum())==v['depth_pixels']
        at=np.column_stack([cx,cy,z[cy,cx],pred[0][j,cy,cx],pred[1][j,cy,cx],supplied[cy,cx]]).astype('<f4')
        assert np.isfinite(at).all()
        data.append(dict(name=n,rays=b64(at.tobytes()),nr=len(at),role=v['role'],supplied=v['depth_pixels'],n=len(xyz),dots=b64(dots.tobytes()),
            image=photo(POOL/'rgb'/(n+'.png'),1120,87)))
    return data
def heldout():
    e=ROOT/'evidence'
    def rows(key):
        with (e/(key+'.csv')).open(encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))
    d={}
    for r in rows('photo_test'):
        name='%03d_%s'%(int(r['idx']),r['lens'])
        d.setdefault(name,{})[r['method']]=dict(ssim=float(r['ssim_gray']),mae=float(r['mae_rgb']),area=float(r['coverage']))
    for r in rows('line_of_sight'):
        s=d['%03d_%s'%(int(r['index']),r['stream'])][r['method']]
        s.update(n=int(r['n']),within=float(r['within_05']) if r['within_05'] else None)
    assert len(d)==58
    scenes=[]
    for key,values in d.items():
        group={}
        for k in ('ref','A','B','C','E'):
            group[k]='data:image/jpeg;base64,'+b64((FIG/'novel'/(key+'_'+k+'.jpg')).read_bytes())
        scenes.append(dict(key=key,score=values,rgb=group))
    return dict(scenes=scenes,all=read(e/'photo_test.json')['results'],space=read(e/'space_test.json')['results'])
def build():
    data=dict(layers={k:pack(k) for k in 'ABERH'},images=images(),
        errors=cmap(np.linspace(0,.2,256),0,.2,"error")[:,0,::-1].tolist(),
        colors=cmap(np.linspace(.45,7.5,256))[:,0,::-1].tolist(),
        main=read(ROOT/'evidence/main.json'),replica=read(ROOT/'evidence/replica.json'),
        dims=read(ROOT/'evidence/dimensions.json'),checks=heldout())
    data['dims']['E_expanded']=read(ROOT/'evidence/expanded.json')['dimensions']
    DEST.mkdir(exist_ok=True,parents=True)
    (DEST/'atlas.json').write_text(json.dumps(data,ensure_ascii=False,separators=(',',':')),encoding='utf-8')
def assemble():
    f=Path(__file__).with_name('atlas.html')
    src=f.read_text(encoding='utf-8')
    assert src.count('/*ROOM_DATA*/')==1
    src=src.replace('/*ROOM_DATA*/',(DEST/'atlas.json').read_text(encoding='utf-8'))
    assert src.count('/*HD_E*/')==1
    src=src.replace('/*HD_E*/',b64(zlib.compress((ROOT/'clouds/E_expanded.ply').read_bytes(),1)))
    src=src.replace('/*TEXTURES*/',(DEST/'textures.json').read_text(encoding='utf-8'))
    (ROOT/'02_交互演示.html').write_text(src,encoding='utf-8')
if __name__=='__main__':
    if '--fast' not in sys.argv:build()
    if '--data' not in sys.argv:assemble()
