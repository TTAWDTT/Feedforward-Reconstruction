from tour import *
from plyfile import PlyData,PlyElement
import base64,hashlib,shutil,json
def export(tag):
    pars=load(tag)[0]
    assert len(pars)==6
    x,logs,q,op,rgb,sh=[p.cpu().numpy() for p in pars]
    q/=np.linalg.norm(q,axis=1,keepdims=True)
    alpha=.995/(1+np.exp(-op))
    keep=alpha>.012
    x,logs,q,alpha,rgb,sh=[v[keep] for v in (x,logs,q,alpha,rgb,sh)]
    n=len(x)
    dc=(rgb-.5)/.28209479177387814
    coeff=sh[:,:,[1,2,0]]*np.array([-1,1,-1])[None,None,:]/.48860251190292
    attrs=['x','y','z','nx','ny','nz']+['f_dc_'+str(i) for i in range(3)]+['f_rest_'+str(i) for i in range(9)]+['opacity']+['scale_'+str(i) for i in range(3)]+['rot_'+str(i) for i in range(4)]
    arr=np.column_stack([x,np.zeros_like(x),dc,coeff.reshape(n,9),np.log(alpha/(1-alpha)),logs,q]).astype('<f4')
    assert np.isfinite(arr).all() and arr.shape[1]==len(attrs)
    data=arr.view([(key,'<f4') for key in attrs]).reshape(-1)
    path=P/'Room_GS.ply'
    PlyData([PlyElement.describe(data,'vertex')],text=False,byte_order='<').write(str(path))
    a=PlyData.read(str(path))['vertex']
    assert len(a.data)==n
    np.testing.assert_allclose(.5+.28209479177387814*a['f_dc_0'],rgb[:,0],atol=2e-6)
    np.testing.assert_allclose(-.48860251190292*a['f_rest_2'],sh[:,0,0],atol=2e-6)
    print('gaussians',n,'bounds',x.min(0),x.max(0),flush=True)
    # 26 B per gaussian. Normalized XYZ, log axes, quaternion, opacity, base and directional colour.
    assert x.min()>-.5 and np.all(x.max(0)<[4.5,9.5,4.5])
    pos=np.rint((x+.5)*np.array([13107.,6553.5,13107.])).astype('<u2')
    def byte(v):return np.rint(v).clip(0,255).astype('u1')
    values=np.column_stack([pos.view('u1'),byte((logs+7)*54),byte(q*127+128),byte(alpha*255),byte((rgb+.15)*190),byte(sh.reshape(n,9)*350+128)])
    assert values.shape==(n,26)
    (D/'web.bin').write_bytes(values.tobytes())
    save(P/'results/model.json',dict(checkpoint=tag,trained_count=len(op),web_count=n,sh_degree=1,sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
def html(tag):
    source=Path(__file__).with_name('viewer.html').read_text(encoding='utf8')
    def img64(p):return 'data:image/jpeg;base64,'+base64.b64encode(p.read_bytes()).decode()
    scores=read(D/(tag+'_test')/'summary.json')
    cameras=read(F/'test_camera.json')
    for r,m in zip(scores['views'],cameras):
        assert r['key']=='%03d_%d'%(m['index'],m['stream'])
        r['pose']=m['pose']
    values=[]
    for r in scores['views']:
        key=r['key'];paths=[D/(tag+'_test')/(key+'_'+name+'.jpg') for name in ('real','E','GS')]
        paths.append(Path(os.environ.get('ROOM_TEXTURE',Path(os.environ.get('BASE','outputs/Room3D'))/'figures/texture'))/(key+'projected.jpg'))
        values.append([img64(p) for p in paths])
    photos=[]
    for j in [10,1,13,14,3,7,5,6]:
        p=D/tag/('s%d.jpg'%j)
        photos.append(img64(p))
    payload=json.dumps(dict(poses=[shots[i] for i in [10,1,13,14,3,7,5,6]],photos=photos,scores=scores,views=values),separators=(',',':'))
    s=source.replace('/*PAYLOAD*/',payload).replace('/*GAUSSIANS*/',base64.b64encode((D/'web.bin').read_bytes()).decode())
    (P/'01_高斯漫游.html').write_text(s,encoding='utf8')
if __name__=='__main__':
    (P/'results').mkdir(exist_ok=True)
    if 'model' in sys.argv:export(sys.argv[1])
    if 'html' in sys.argv:html(sys.argv[1])
