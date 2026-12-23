"""Re-render a standard degree-one Gaussian PLY. Fixed model, no checkpoint needed."""
from tour import *
from plyfile import PlyData
def decode(path):
    a=PlyData.read(str(path))['vertex']
    def col(group):return np.stack([a[key] for key in group],1)
    dc=.5+.28209479177387814*col(['f_dc_'+str(j) for j in range(3)])
    b=col(['f_rest_'+str(j) for j in range(9)]).reshape(-1,3,3)
    sh=b[:,:,[2,0,1]]*np.array([-.48860251190292,-.48860251190292,.48860251190292])
    alpha=1/(1+np.exp(-a['opacity']))/.995
    return [T(z) for z in [col('xyz'),col(['scale_'+str(j) for j in range(3)]),col(['rot_'+str(j) for j in range(4)]),np.log(alpha/(1.-alpha)),dc,sh]]
def verify():
    params=decode(P/'Room_GS.ply')
    cams=read(F/'test_camera.json')
    refs=np.load(F/'test_ref.npz')['rgb']
    assert len(cams)==len(refs)==58
    from photos3d import F as focal
    s=[]
    for j,(row,im) in enumerate(zip(cams,refs)):
        rgb=splat(params,T(row['pose']),504,378,focal)[0][:,:,:3]
        est=torch.clamp(rgb*255+.5,0,255).byte().cpu().numpy()
        s.append(float(structural(est,im).mean()))
    print('PLY replay full frame mean SSIM',float(np.mean(s)),flush=True)
    assert abs(np.mean(s)-.86056424)<.0002
if __name__=='__main__':verify()
