from tour import *
import subprocess as sp
from render import splat as drawpoints,loadply
W,H,FPS,L=1920,1080,30,150
sequence=[(10,'会议区','从原点云到三维高斯'),(13,'桌面','插座、桌缝与座椅轮廓'),(1,'门侧','屏幕与桌沿'),(14,'窗边','按摩椅与窗框'),(3,'休息区','沙发与隔架'),(7,'隔架','植物、柜格与远处门框'),(5,'回望','穿过会议区的视线'),(6,'全景','同一场景的连续视差')]
def pose(j,t):
    k=sequence[j][0]
    a,b,f=shots[k];a=np.array(a);b=np.array(b)
    rt=unit(np.cross(b-a,[0,0,1]));fw=unit(b-a)
    v=-.5*math.cos(np.pi*t)
    if j%2:v=-v
    return a+v*(rt*.33+fw*.13),b-v*.14*rt,f-4*v
def movie(tag):
    P.mkdir(exist_ok=True,parents=True)
    params=load(tag)[0]
    x,c=loadply(Path(os.getenv('BASE','outputs/Room3D'))/'clouds/E_expanded.ply')
    cmd=['ffmpeg','-y','-nostdin','-loglevel','error','-f','rawvideo','-pix_fmt','bgr24','-s','1920x1080','-framerate','30','-i','pipe:0','-an','-sn','-dn','-vf','scale=out_color_matrix=bt709,format=yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-c:v','h264_nvenc','-preset','p5','-rc','vbr','-cq','16','-b:v','0','-movflags','+faststart',str(P/'room-tour.mp4')]
    t=time.time();enc=sp.Popen(cmd,stdin=sp.PIPE)
    for j,(index,name,sub) in enumerate(sequence):
        old=None
        for k in range(L):
            progress=k/(L-1)
            if not j:progress=max(0.,(progress-.58)/.42)
            shot=pose(j,progress)
            if j or progress>0 or k==0:master=image(params,shot,W,H)
            frame=master.copy()
            if j==0 and k<84:
                if old is None:
                    a,b,f=shot
                    corners=camera(a,b).cpu().numpy()
                    q=(x-corners[:3,3])@corners[:3,:3]
                    old=drawpoints(q,c,W,H,W/2/np.tan(np.deg2rad(f/2)),False,.015,np.array([13,23,28],'u1'))[0][:,:,::-1].copy()
                split=int(np.clip((k-12)/62,0,1)*W)
                frame[:,split:]=old[:,split:]
            enc.stdin.write(frame.tobytes())
        print(j,round(time.time()-t,1),flush=True)
    enc.stdin.close();assert enc.wait()==0
if __name__=='__main__':movie(sys.argv[1])
