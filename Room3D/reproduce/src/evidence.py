"""Project evidence exports. Executed after the complete suite, before bundling."""
from bench import *
from cal_check import check,stats
from geometry import Kmat
from poses import sim3
from scipy.spatial.transform import Rotation
from scipy.stats import rankdata
def specimens(out):
    scans=[]
    for idx in [104318,104938,105440]:
        d=CACHE/str(idx)
        fs=np.load(d/'scans.npy');ii=np.load(d/'lidarimu.npy');p=np.load(d/'pts.npy')
        t=read(d/'clock.json')
        scans.append(dict(id=idx,video_frames=len(p),duration_s=p[-1]+1001/30000,n_scans=len(fs),
          returns_including_invalid=int(fs[:,4].sum()),lidar_imu=len(ii),**{key:t[key] for key in
          ['delay_s','skew_ppm','rmse_train','rmse_hold','rmse_unaligned_hold','corr_hold','held_samples']}))
    csvsave(out/'captures.csv',scans)
    calibration=read(CACHE/'104318/calibration.json');comparison=check()
    old=read(CACHE/'104938/check.json')
    for k in comparison:
        assert len(comparison[k])==len(old[k])
        for a,b in zip(comparison[k],old[k]):
            assert all(abs(v-b[j])<.0001 for j,v in a.items())
    row={k:stats(comparison[k]) for k in comparison}
    for key in ['train','dev','dev_initial']:row['fit_recording_'+key]=stats(calibration[key])
    save(out/'calibration_scores.json',row)
    csvsave(out/'calibration_views.csv',[dict(setting=k,**q) for k in comparison for q in comparison[k]])
    mats=[]
    for k in [0,1]:
        R=np.array(calibration['R'][k]);C=np.array(calibration['C'][k]);m=np.eye(4);m[:3,:3]=R;m[:3,3]=-R@C
        mats.append(m)
    save(out/'extrinsics.json',dict(order='index by stream, column vectors, x right / y down / z forward',
         units='metre, second',time_adjust_s=calibration['dt'],R=calibration['R'],C_in_lidar=calibration['C'],
         lidar_to_optical=mats,K1120x840=Kmat(1120,840,101),K504x378=Kmat(504,378,101),
         K960x800_calibration=Kmat(960,800,116)))
    obs=[]
    pool=read(ev.POOL/'views.json');las=read(CACHE/'survey/lidar_poses.json')
    r=read(ev.RUNS/'b20/run.json')
    for idx,v in zip(r['ids'],r['views']):
        q=pool[idx];T=np.eye(4);T[:3,:3]=np.array(q['V']).T
        obs.append(dict(order=len(obs),name=q['name'],frame=q['video_frame'],stream=q['stream'],
          role=q['role'],pts_s=q['time_pts_s'],lidar_t_s=q['t_s_lidar'],projected=q['n_laser'],
          supplied=v['depth_pixels'],rgb_sha256=v['rgb_sha256']))
    csvsave(out/'views.csv',obs)
    results={}
    for m in ('a20','b20'):
        rec=read(ev.RUNS/m/'run.json');orig=np.load(ev.RUNS/m/'result.npz');rep=np.load(ev.RUNS/(m+'_repeat')/'result.npz')
        checks={k:np.array_equal(orig[k],rep[k]) for k in orig.files}
        assert all(checks.values())
        T=orig['camera_poses']
        U=np.stack([las[v['name']] for v in rec['views']])
        s=[v['role']=='support' for v in rec['views']]
        test=[v['role']=='test' for v in rec['views']]
        R,t,scale=sim3(T[s,:3,3],U[s,:3,3],False)
        e=np.linalg.norm(T[:,:3,3]@R.T+t-U[:,:3,3],axis=1)
        angle=np.degrees(Rotation.from_matrix(U[:,:3,:3].transpose(0,2,1)@R@T[:,:3,:3]).magnitude())
        results[m]=dict(full_replay_identical=checks,model_pose=T,reference_pose=U,
          SE3_for_camera_diagnostic_only=dict(R=R,t=t,scale=scale),center_errors_m=e,angle_errors_deg=angle,
          median_test_center_m=np.median(e[test]),median_test_angle_deg=np.median(angle[test]),
          seconds=rec['seconds'],peak_GiB=rec['peak_GiB'])
    save(out/'cameras.json',results)
    print('camera errors',[(k,round(v['median_test_center_m'],4),round(v['median_test_angle_deg'],3)) for k,v in results.items()])
def ablations(out):
    grid=[];per=[]
    for d in sorted(ev.RUNS.glob('[ab]??')):
        if not (d/'run.json').exists():continue
        r=read(d/'run.json')
        if len(r['ids'])<20:continue
        s=ev.measure_run(d.name,which=['v01','v19','v25','v38'])
        grid.append(dict(run=d.name,images=len(r['ids']),width=r['width'],height=r['height'],mode=r['mode'],
          depth_pixels=sum(q['depth_pixels'] for q in r['views']),peak_GiB=r['peak_GiB'],seconds=r['seconds'],
          **s['macro'],ids=' '.join(str(i) for i in r['ids'])))
        per.extend([dict(run=d.name,**q) for q in s['per_view']])
    csvsave(out/'ablation.csv',grid);csvsave(out/'ablation_views.csv',per)
if __name__=='__main__':
    out=Path(sys.argv[1]);out.mkdir(exist_ok=True,parents=True)
    specimens(out);ablations(out)
