"""Rebuild the supplemental E point cloud and verify the supplemental experiments."""
from pathlib import Path
from capture import CACHE,read,save
from evaluate import RUNS
from render import loadply
from scale import measure
import numpy as np,sys,cv2,hashlib
def check_crops():
    from edge_mask import exclude
    primary=read(RUNS/'b20/run.json')
    views=read(CACHE/'pool/views.json')
    poses=np.load(RUNS/'b20/result.npz')['camera_poses']
    for name in ('vertical_up','vertical_trim'):
        root=CACHE/name
        meta=read(root/'views.json')
        predicted=read(root/'predicted.json')
        assert len(meta)==32
        for j,(v,i) in enumerate(zip(meta,primary['ids'])):
            old=views[i]
            for k in ['name','i','video_frame','stream','id','time_pts_s','hfov']:
                assert v[k]==old[k]
            assert v['role']=='rgb' and v['n_laser']==0
            T=poses[j].astype('d')
            T[:3,:3]=T[:3,:3]@np.array(old['V']).T@np.array(v['V'])
            np.testing.assert_allclose(T,np.array(predicted[v['name']]),atol=2.e-6)
            a=cv2.imread(str(root/'rgb'/(v['name']+'.png')))
            assert a.shape==(840,1120,3)
            if name=='vertical_trim':
                assert np.all(a[exclude(v['name'],1120,840)]==[104,116,124])
    print('Additional views share the same 32 source frames and predicted camera centres. Exclusion masks verified.',flush=True)
def describe(p,finish,grid):
    x,c=loadply(p)
    details=read(finish)
    with Path(p).open('rb') as stream:
        digest=hashlib.file_digest(stream,'sha256').hexdigest()
    return dict(vertices=len(x),source='32 original perspectives plus 32 upward and 32 downward views of the same lens/frame pairs',
            pitch_deg=[-33,35],registered_images=96,new_range_samples=0,extra_pose_source='predicted b20 plus crop rotations',
            exclusion_mask='edge_mask.py',grid=read(grid),finish=details,dimensions=measure(x),sha256=digest)
def build(root,out):
    import joint,finish_cloud
    root=Path(root);out=Path(out)
    (out/'clouds').mkdir(parents=True,exist_ok=True)
    (out/'evidence').mkdir(parents=True,exist_ok=True)
    check_crops()
    T=read(root/'evidence/placement.json')['b20']['rigid']
    tmp=out/'work'
    joint.fuse(tmp,T,params=(.010,.14,2),style='joint10',masked=True)
    dest=out/'clouds/E_expanded.ply'
    finish_cloud.process(tmp/'joint10.ply',root,dest,finish=True,masked=True,gain_power=1.)
    info=dest.with_suffix('.json').replace(tmp/'joint11.json')
    save(out/'evidence/expanded.json',describe(dest,info,tmp/'joint10.json'))
def run_audit(root,folder,out,part,collect=False,art=None):
    from coverage3d import fixture,bench,build
    import photos3d
    root=Path(root);out=Path(out);folder=Path(folder)
    out.mkdir(parents=True,exist_ok=True)
    if collect:
        build(part,folder)
        photos3d.collect(part,folder)
        if part=='test':
            from raytest import capture_test
            capture_test(folder)
    fixture()
    cloud=root/'clouds/E_expanded.ply'
    bench(part,folder,root,cloud,out/('space_'+part+'.json'))
    photos3d.compare(root,folder,part,{'E':cloud},out/('photo_'+part+'.json'),posters=art,ray_check=(part=='test'))
    if part=='test' and (out/'photo_dev.csv').exists():
        import repeat_check
        save(out/'pose_sensitivity.json',repeat_check.check(folder,out))
def verify(root,out):
    from audit_snapshot import near,filehash
    check_crops()
    e=Path(root)/'evidence'
    f=Path(root)/'clouds/E_expanded.ply'
    rec=read(e/'expanded.json')
    assert rec['sha256']==filehash(f)
    x,c=loadply(f)
    assert len(x)==rec['vertices'] and x.shape==c.shape and np.isfinite(x).all() and c.std()>20
    near(measure(x),rec['dimensions'],'E.dimensions',1.e-5)
    del x,c
    ids=set()
    for part,count in [('dev',15),('test',29)]:
        source=CACHE/'holdout'
        data=read(source/(part+'.json'))
        assert count==len(data['indices']) and not ids.intersection(data['indices'])
        ids.update(data['indices'])
        frames=read(source/(part+'_camera.json'))
        assert [(v['index'],v['stream']) for v in frames]==[(i,j) for i in data['indices'] for j in [0,1]]
        assert ids.isdisjoint(r['i'] for r in read(CACHE/'pool/views.json'))
        run_audit(root,source,out,part)
        near(read(out/('space_'+part+'.json')),read(e/('space_'+part+'.json')),part+'.3d',2.e-5)
        near(read(out/('photo_'+part+'.json')),read(e/('photo_'+part+'.json')),part+'.rgb',2.e-4)
    near(read(out/'pose_sensitivity.json'),read(e/'pose_sensitivity.json'),'repeat',2.e-4)
    for key in ('line_of_sight','equal_grid'):
        near(read(out/(key+'.json')),read(e/(key+'.json')),key,2.e-5)
    print('PASS: expanded cloud, image masks, geometric coverage and held-out image metrics.')
if __name__=='__main__':
    mode=sys.argv[1]
    if mode=='build':build(*sys.argv[2:4])
    elif mode=='collect':
        root=Path(sys.argv[2])
        for part in ['dev','test']:run_audit(root,CACHE/'holdout',root/'evidence',part,True)
    else:raise ValueError(mode)
