"""Offline CPU checks, CUDA replay and training in a fresh output folder."""
import sys,os,subprocess,argparse,hashlib,json
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
BASE=ROOT.parent/'Room3D'
def hashfile(f):
    with f.open('rb') as h:return hashlib.file_digest(h,'sha256').hexdigest()
def check():
    paths=(ROOT/'SHA256SUMS.txt').read_text('utf8').splitlines()
    for line in paths:
        h,f=line.split('  ',1)
        path=(ROOT/f).resolve()
        assert path.is_relative_to(ROOT) and hashfile(path)==h,f
    print('PASS: all',len(paths),'files')
def verify():
    import numpy as np,cv2
    from prep import F,read,P,D
    from score_geo import validate
    from photos3d import render,RADIUS,structural,F as focal
    from render import loadply
    from audit_snapshot import near
    e=ROOT/'results'
    cams=read(F/'test_camera.json');refs=np.load(F/'test_ref.npz')['rgb']
    m=read(e/'training_views.json')
    forbidden=set(read(F/'test.json')['indices']+read(F/'dev.json')['indices'])
    assert len(m)==327 and not forbidden.intersection(v['index'] for v in m)
    assert len(forbidden)==44 and len(set(v['index'] for v in m))==104
    assert len({(r['index'],r['lens']) for r in m})==161
    result=read(e/'summary.json')
    predicted=np.load(e/'raw.npz')['rgb']
    assert refs.shape==predicted.shape==(58,378,504,3)
    tri=read(ROOT/'results/model.json')
    assert tri['sha256']==hashfile(ROOT/'Room_GS.ply')
    x,c=loadply(BASE/'clouds/E_expanded.ply')
    for meta,r,ref,img in zip(cams,result['views'],refs,predicted):
        assert r['key']=='%03d_%d'%(meta['index'],meta['stream'])
        _,z=render(x,c,np.asarray(meta['pose'],'f'),focal,RADIUS)
        mask=z<1.e5;inside=cv2.erode(mask.astype('u1'),np.ones((11,11),'u1'),borderType=cv2.BORDER_CONSTANT,borderValue=0)>0
        d=img.astype('f')-ref
        near(r,dict(GS_ssim=structural(img,ref)[inside].mean(),GS_mae=abs(d).mean(-1)[mask].mean(),GS_psnr=10*np.log10(255**2/(d[mask]**2).mean())),r['key'],2.e-4)
    for k in result['views'][0]:
        if k!='key':near(np.mean([r[k] for r in result['views']]),result['results'][k],k)
    print('PASS: disjoint training views, Gaussian metrics on 58 frames')
    del x,c,predicted,refs
    validate('test',['metric','mls','consensus'])
    for group in ('metric','mls','consensus'):
        near(read(D/'geo_test'/(group+'.json')),read(e/'geo_test'/(group+'.json')),group,2.e-4)
    print('PASS: all three geometry exports')
def command(script,*args):
    subprocess.run([sys.executable,'-B','-u',str(HERE/(script+'.py')),*map(str,args)],check=True)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['hashes','verify','replay','train'])
    parser.add_argument('--cache',type=Path)
    parser.add_argument('--model',type=Path)
    parser.add_argument('--out',type=Path)
    a=parser.parse_args()
    if not __debug__:raise RuntimeError('Run without -O')
    if a.mode=='hashes':return check()
    if not (BASE/'reproduce/src').exists():raise SystemExit('Keep Room3D and Room3D_HD together')
    src=BASE/'reproduce/src';vendor=BASE/'reproduce/vendor'
    sys.path[:0]=[str(HERE),str(src),str(vendor)]
    out=(a.out or Path.cwd()/('hd_'+a.mode)).resolve()
    out.mkdir(exist_ok=True,parents=True)
    if any(out.iterdir()):raise SystemExit('Use an empty output folder')
    os.environ.update(PYTHONPATH=os.pathsep.join(map(str,[HERE,src,vendor])),PYTHONUTF8='1',PYTHONDONTWRITEBYTECODE='1',
                      BASE=str(BASE),PROD=str(ROOT),HOLD=str(BASE/'reproduce/data/holdout'),PLUS=str(out),ROOM_CACHE=str(BASE/'reproduce/data'),OPENBLAS_NUM_THREADS='2',OMP_NUM_THREADS='4')
    if a.mode=='verify':return verify()
    if not (HERE/'splat.dll').is_file():raise SystemExit('Compile splat.cu with build.cmd first')
    command('raster')
    if a.mode=='replay':return command('replay')
    if not a.cache or not a.model:raise SystemExit('Training requires --cache and --model')
    cache=a.cache.resolve();model=a.model.resolve()
    assert (cache/'survey/hits.npy').exists() and (cache/'vertical_trim/views.json').exists()
    assert hashfile(model/'model.safetensors')==json.loads((BASE/'reproduce/model/manifest.json').read_text())['sha256']
    prod=out/'generated';prod.mkdir()
    base_run=cache.parent
    for required in [base_run/'clouds/E_expanded.ply',cache/'holdout/test_ref.npz',base_run/'evidence/placement.json']:
        if not required.is_file():raise SystemExit(f'Missing {required}. Rebuild the main run with --showcase.')
    os.environ.update(PROD=str(prod),ROOM_CACHE=str(cache),ROOM_MODEL=str(model),
                      BASE=str(base_run),HOLD=str(cache/'holdout'),ROOM_CONFIG=str(BASE/'reproduce/model/config.json'))
    command('prep','views','scan');command('extra')
    command('hi',840,22);command('geometry_hd')
    command('paint_hd')
    command('train','g1',2400,512,'none',0)
    command('hybrid','g1');command('clean');command('smooth')
    command('refine','g1','seed2',132000);command('train','g2',3800,832,'seed2',1)
    command('refine','g2','seed3',168000);command('train','g3',4500,1120,'seed3',1)
    command('finish');command('select_hd');command('fusion')
    command('train','g4',3250,832,'g3',1)
    command('score_geo','test','metric','mls','consensus','E')
    texture=out/'texture'
    subprocess.run([sys.executable,'-B',str(src/'projective.py'),str(base_run),str(texture),'test','--images'],check=True)
    os.environ['ROOM_TEXTURE']=str(texture)
    command('audit','g4_mid','test');command('tour','g4_mid');command('export','g4_mid','model','html')
    command('movie_clean','g4_mid')
if __name__=='__main__':main()
