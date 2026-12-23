from prep import *
from render import loadply
from photos3d import render,RADIUS,structural,F as focal
from views import sparse,raster
from scale import measure
from coverage3d import stats
import csv
root=Path(os.environ.get('BASE','outputs/Room3D'))
def validate(part,models):
    dest=D/('geo_'+part)
    dest.mkdir(exist_ok=True)
    cams=read(F/(part+'_camera.json'))
    ref=np.load(F/(part+'.npz'))['xyz']
    photos=np.load(F/(part+'_ref.npz'))['rgb']
    if part=='test':ranges=np.load(F/'test_ranges.npz')['depth']
    else:
        ranges=np.stack([raster(sparse(105440,r['index'],r['stream'],np.array(r['V']),1120,840,101),504,378) for r in cams])
    for model in models:
        if model=='E':x,c=loadply(root/'clouds/E_expanded.ply')
        elif model=='scan':
            a=np.load(D/'scanRGB.npz');x=np.load(D/'surface.npy')[a['ok'],:3];c=a['c'][a['ok']]
        else:x,c=loadply(P/('HD_'+model+'.ply'))
        assert np.isfinite(x).all()
        rec=[]
        errors=[]
        def stat(e):
            return dict(n=len(e),within05=float((abs(e)<=.05).mean()),front10=float((e<-.1).mean()),mae=float(np.abs(e[e<100]).mean()),medae=float(np.median(abs(e[e<100]))),p90=float(np.percentile(abs(e[e<100]),90)))
        for row,z,img in zip(cams,ranges,photos):
            k='%03d_%d'%(row['index'],row['stream'])
            rgb,d=render(x,c,np.asarray(row['pose'],'f'),focal,RADIUS)
            e=(d-z)[z>0];errors.append(e)
            rec.append(dict(view=k,ssim=float(structural(rgb,img).mean()),**(stat(e) if len(e) else dict(n=0))))
            cv2.imwrite(str(dest/(k+'_'+model+'.jpg')),rgb[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,96])
        out=dict(model=model,points=len(x),per_view=rec,summary=stat(np.concatenate(errors)),mean_ssim=np.mean([r['ssim'] for r in rec]),spatial=stats(cKDTree(x).query(ref,workers=4)[0]),dims=measure(x))
        print(model,len(x),out['summary'],out['mean_ssim'],out['spatial'],flush=True)
        save(dest/(model+'.json'),out)
        del x,c
if __name__=='__main__':validate(sys.argv[1],sys.argv[2:])
