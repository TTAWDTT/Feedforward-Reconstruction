"""Portable offline checks, PLY export, CUDA replay, and source-data rebuild.
Run from any directory. Inputs are located relative to this file. Output is separate.
"""
from pathlib import Path
import os,sys,subprocess,argparse,hashlib,datetime,json,shutil
HERE=Path(__file__).resolve().parent
PKG=HERE.parent
S=HERE/'src';D=HERE/'data'
MODELS=HERE/'model'
if not __debug__:raise SystemExit('Do not run with -O because numerical checks use assertions.')
def args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('command',choices=['hashes','verify','validate-3d','texture','export','infer','extend','sensitivity','stability','fit','from-raw','from-cache','download'])
    p.add_argument('--out',type=Path,help='New directory. Existing nonempty output is never overwritten.')
    p.add_argument('--model',type=Path,help='Folder with model.safetensors and optional config.json, or checkpoint path.')
    p.add_argument('--raw',type=Path,help='Parent of 20261205_*_multi folders')
    p.add_argument('--cache',type=Path,help='A previous full replay data/ directory with decoded frames and laser.bin')
    p.add_argument('--showcase',action='store_true',help='Also rebuild R, H, E and supplemental tests with from-raw or from-cache')
    return p.parse_args()
def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def integrity():
    files=(PKG/'SHA256SUMS.txt').read_text('utf-8').splitlines()
    for line in files:
        expected,rel=line.split('  ',1)
        f=(PKG/rel).resolve()
        assert f.is_relative_to(PKG) and f.is_file(),rel
        assert digest(f)==expected,'File checksum mismatch: '+rel
    print('PASS:',len(files),'files verified')
def setup(path,pool,runs):
    env={'ROOM_CACHE':path,'ROOM_POOL':pool,'ROOM_RUNS':runs,'PYTHONDONTWRITEBYTECODE':'1','PYTHONUTF8':'1',
         'OPENBLAS_NUM_THREADS':'2','MKL_NUM_THREADS':'4','OMP_NUM_THREADS':'4'}
    for k,v in env.items():os.environ[k]=str(v)
    sys.dont_write_bytecode=True
    sys.path[:0]=[str(S),str(HERE/'vendor')]
    os.environ['PYTHONPATH']=os.pathsep.join([str(S),str(HERE/'vendor'),os.environ.get('PYTHONPATH','')])
def command(script,*argv):
    subprocess.run([sys.executable,'-u',str(S/script),*map(str,argv)],check=True)
def model_ready(model,out):
    if model is None:raise SystemExit('Supply --model PATH to the checkpoint directory, or use download first.')
    path=model.resolve() if model.is_file() else model.resolve()/'model.safetensors'
    meta=json.loads((MODELS/'manifest.json').read_text())
    if not path.is_file() or digest(path)!=meta['sha256']:raise SystemExit('Missing checkpoint or SHA-256 mismatch.')
    cfg=MODELS/'config.json'
    if digest(cfg)!=meta['config_sha256']:raise SystemExit('Mismatched model configuration.')
    os.environ['ROOM_MODEL']=str(path.parent)
    os.environ['ROOM_CONFIG']=str(cfg)
    os.environ['ROOM_CHECKPOINT']=str(path)
    os.environ['TORCH_HOME']=str(out/'torch')
    os.environ['HF_HUB_OFFLINE']='1'
    print('Verified checkpoint and configuration',flush=True)
def stage_cache(path,out):
    """Re-use only decoded sensor bytes. Recompute timestamps, trajectory, calibration and all downstream products."""
    import numpy as np
    from frames import choose
    for key in ('105440','104318','104938'):
        src=path/key
        dst=out/'data'/key
        dst.mkdir(parents=True,exist_ok=True)
        for name in ('camera.json','camera.npy','lidarimu.npy','scans.npy','exposure.npy','pts.npy','laser.bin'):
            shutil.copyfile(src/name,dst/name)
        arr=np.load(dst/'scans.npy')
        assert (dst/'laser.bin').stat().st_size==int(arr[:,4].sum())*28
        assert np.all(arr[:,3]==np.r_[0,np.cumsum(arr[:-1,4])])
        chosen=choose(key,1.0 if key=='105440' else 2.5)
        original=np.loadtxt(src/'frames.txt')
        assert chosen.shape==original.shape and np.array_equal(chosen[:,0],original[:,0])
        assert np.max(np.abs(chosen-original)) < 0.000001
        np.savetxt(dst/'frames.txt',chosen,fmt='%d %.6f %.6f')
        (dst/'raw').mkdir()
        for i in range(len(chosen)):
            for k in (0,1):
                name=f'{i:03}_{k}.jpg'
                shutil.copyfile(src/'raw'/name,dst/'raw'/name)
        print('Decoded inputs verified',key,len(chosen),int(arr[:,4].sum()),flush=True)
def raw_pipeline(path,out,showcase,cache=None):
    if cache is not None:
        stage_cache(cache.resolve(),out)
        command('sync.py')
    else:
        os.environ['ROOM_RAW']=str(path.resolve())
        if not all((path/f'20261205_{s}_multi').is_dir() for s in [105440,104318,104938]):raise SystemExit('Missing original data folders.')
        for script in ['capture.py','sync.py','frames.py']:
            command(script,*(() if script=='sync.py' else ('105440','104318','104938')))
    command('odometry.py','105440','104318','104938')
    command('calibrate.py','104318','fit','104938')
    command('cal_check.py',out/'data/104938/check.json')
    for script in ['views.py','pitch.py','extend.py','replica.py','reference.py','poses.py']:command(script)
    command('forward.py','a20:mid:504:rgb','b20:mid:504:clean','a01:core:448:rgb','b01:core:448:raw')
    command('bench.py',out/'evidence','main','a20','b20')
    command('bench.py',out/'evidence','short','a01','b01')
    if showcase:
        command('extra_views.py','rear','front')
        command('auxiliary.py',out)
    export_ply(out,None,showcase)
    if showcase:
        os.environ['ROOM_OUT']=str(out)
        command('showcase_export.py')
        command('expand.py','crop','infer')
        command('extension.py','build',out,out)
        command('extension.py','collect',out)
    setup(out/'data',out/'data/replica',out/'data/runs2')
    seq=','.join(str(x) for x in range(32))
    command('forward.py','a2:'+seq+':504:rgb','b2:'+seq+':504:clean')
    command('bench.py',out/'evidence','replica','a2','b2','--depth-only')
def export_ply(out,fixed,scan=False):
    from volume import fuse
    from deliver import clouds
    for n in ['a20','b20']:fuse(n,step=.012,tau=.14,suffix='_fine')
    clouds(out,fixed,scan)
    for k in ('A_visual.ply','B_sparse.ply'):
        f=out/'clouds'/k
        if not (PKG/'clouds'/k).is_file():
            print(k, digest(f))
            continue
        print(k, 'matches saved file' if digest(f)==digest(PKG/'clouds'/k) else 'differs from archived file: compare metrics on this device')
def main():
    a=args()
    if a.command=='hashes':integrity();return
    if a.command=='from-raw' and not a.raw:raise SystemExit('Supply --raw PATH')
    if a.command=='from-cache' and not a.cache:raise SystemExit('Supply --cache PATH')
    if a.showcase and a.command not in ('from-raw','from-cache'):raise SystemExit('Use --showcase with from-raw or from-cache')
    out=(a.out or Path.cwd()/('replay_'+a.command+'_'+datetime.datetime.now().strftime('%Y%m%d_%H%M%S'))).resolve()
    out.mkdir(exist_ok=True,parents=True)
    if any(out.iterdir()):raise SystemExit('Please use an empty output directory. No files changed.')
    print('Writing to',out,flush=True)
    if a.command=='download':
        from huggingface_hub import hf_hub_download
        spec=json.loads((MODELS/'manifest.json').read_text('utf-8'))
        f=hf_hub_download(spec['repository'],'model.safetensors',revision=spec['revision'],local_dir=out)
        assert digest(f)==spec['sha256']
        shutil.copyfile(MODELS/'config.json',out/'config.json')
        print('PASS: weight verified');return
    if a.command in ('infer','extend','sensitivity','from-raw','from-cache'):model_ready(a.model,out)
    if a.command in ('from-raw','from-cache'):
        setup(out/'data',out/'data/pool',out/'data/runs')
        raw_pipeline(a.raw,out,a.showcase,a.cache if a.command=='from-cache' else None);return
    runs=D/'runs' if a.command in ('verify','validate-3d') else out/'runs'
    setup(D,D/'pool',runs)
    if a.command=='texture':
        import projective
        from audit_snapshot import near
        from capture import read
        sys.argv.append('--images')
        for phase in ['dev','test']:
            projective.verify(PKG,out,phase)
            name='projection_'+phase+'.json'
            near(read(out/name),read(PKG/'evidence'/name),phase+'.texture',5.e-4)
        print('PASS: fixed and projected colours compared on identical E masks.')
        return
    if a.command in ('verify','validate-3d'):
        if a.command=='verify':
            from audit_snapshot import verify
            verify(PKG,out)
            import stability
            stability.verify(PKG,out)
        import extension
        extension.verify(PKG,out)
        return
    if a.command=='extend':
        (runs/'b20').mkdir(parents=True)
        for f in ('run.json','result.npz'):shutil.copyfile(D/'runs/b20'/f,runs/'b20'/f)
        command('expand.py','infer')
        command('extension.py','build',PKG,out)
        name='clouds/E_expanded.ply'
        print(name, 'matches saved file' if digest(out/name)==digest(PKG/name) else 'differs from archived file: compare geometry on this device')
        return
    if a.command=='stability':
        command('stability.py','refit',PKG,out);return
    if a.command=='fit':
        alt=out/'data';shutil.copytree(D/'104318',alt/'104318',ignore=shutil.ignore_patterns('calibration.json'))
        shutil.copytree(D/'104938',alt/'104938',ignore=shutil.ignore_patterns('check.json'))
        setup(alt,D/'pool',runs)
        command('calibrate.py','fit');command('cal_check.py',out/'refit.json');return
    if a.command=='export':
        for n in ('a20','b20'):
            (runs/n).mkdir(parents=True)
            for f in ('run.json','result.npz'):shutil.copyfile(D/'runs'/n/f,runs/n/f)
    if a.command=='infer':
        command('forward.py','a20:mid:504:rgb','b20:mid:504:clean')
        import numpy as np
        for n in ('a20','b20'):
            ref=np.load(D/'runs'/n/'result.npz');new=np.load(runs/n/'result.npz')
            print(n,'exact output comparison',{k:np.array_equal(new[k],ref[k]) for k in ref.files},flush=True)
    if a.command=='sensitivity':
        (runs/'b20').mkdir(parents=True)
        for f in ('run.json','result.npz'):shutil.copyfile(D/'runs/b20'/f,runs/'b20'/f)
        command('intervention.py',out,'--run');return
    command('bench.py',out/'evidence','main','a20','b20')
    export_ply(out,PKG/'evidence/placement.json')
    print('DONE',out)
if __name__=='__main__':main()
