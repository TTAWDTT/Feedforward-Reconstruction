"""Produce depth/overlay plates from the input pixels. No hand-retouching."""
from scene import *
from overlay import dataset,decode,global_shutter,W,H,FOV,K,perspective
from evaluate import read,POOL
from views import raster
from PIL import Image,ImageFont,ImageDraw
FIG=ROOT/'figures'
def jpg(p,im,quality=96):
    p=Path(p);p.parent.mkdir(exist_ok=True,parents=True)
    cv2.imencode('.jpg',im,[cv2.IMWRITE_JPEG_QUALITY,quality,cv2.IMWRITE_JPEG_SAMPLING_FACTOR,cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])[1].tofile(p)
def cmap(z,lo=.45,hi=7.5,style='depth'):
    v=np.rint(np.clip((z-lo)/(hi-lo),0,1)*244).astype('u1')
    if style=='depth':return cv2.applyColorMap(249-v,cv2.COLORMAP_TURBO)
    return cv2.applyColorMap(v+6,cv2.COLORMAP_INFERNO)
def dots(img,u,v,z,colors,r=1.85,dim=.72,opacity=.94):
    # Point-level depth test, larger glyphs only for readability.
    y,x=img.shape[:2];p=np.zeros((y,x,3),'u1');ii=np.argsort(z)[::-1]
    for j in ii:
        cv2.circle(p,(int(np.rint(u[j]*8)),int(np.rint(v[j]*8))),int(r*8),tuple(int(q) for q in colors[j]),-1,cv2.LINE_AA,3)
    b=cv2.addWeighted(img,dim,np.zeros_like(img),0,0)
    k=np.max(p,axis=-1)>10
    edge=(cv2.dilate(k.astype('u1'),np.ones((3,3),'u1'))>0)&~k
    b[edge]=(b[edge]*.69).astype('u1')
    b[k]=cv2.addWeighted(img,1-opacity,p,opacity,0)[k]
    return b
def projection_plate(n):
    a=np.load(POOL/'ranges'/(n+'.npy'))
    im=cv2.imread(str(POOL/'rgb'/(n+'.png')))
    overlay=dots(im,a[:,0],a[:,1],a[:,2],cmap(a[:,2])[:,0],1.72)
    return overlay
def figures():
    rec=read(RUNS/'b20/run.json')
    preds=[np.load(RUNS/n/'result.npz')['depth_z'] for n in ('a20','b20')]
    for j,v in enumerate(rec['views']):
        n=v['name'];im=cv2.imread(str(POOL/'rgb'/(n+'.png')))
        jpg(FIG/'projection'/(n+'.jpg'),projection_plate(n))
        if v['role']!='test':continue
        z=raster(np.load(POOL/'ranges'/(n+'.npy')),504,378)
        y,x=np.where(z>0)
        for k,label in enumerate(('A','B')):
            err=abs(preds[k][j,y,x]-z[y,x])
            colors=cmap(err,0,.20,'error')[:,0]
            overlay=dots(cv2.cvtColor(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),cv2.COLOR_GRAY2BGR),
                         (x+.5)*1120/504-.5,(y+.5)*840/378-.5,z[y,x],colors,2.8,dim=.48)
            jpg(FIG/'depth'/(n+'_'+label+'_error.jpg'),overlay)
            jpg(FIG/'depth'/(n+'_'+label+'_Z.jpg'),cmap(preds[k][j]))
    for style in ('depth','error'):
        bar=np.tile(np.linspace(0,1,1120),(32,1))
        jpg(FIG/(style+'_scale.jpg'),cmap(bar,0,1,style),100)
def cal():
    z=np.array(read(CACHE/'104318/calibration.json')['z'])
    for i,k,x,der,d,it in dataset(104938,[20]):
        im=global_shutter(104938,i,k,W,H,FOV,np.eye(3))
        for pref,a in [('initial',np.zeros(10)),('fit',z)]:
            R,C,dt=decode(a)
            p=(x+dt*der-C[k])@R[k].T
            uv=perspective(p,K)
            overlay=dots(im,uv[:,0],uv[:,1],p[:,2],np.tile(np.array([40,160,255]) if pref=='initial' else np.array([224,248,0]),(len(x),1)),1.85,.92)
            jpg(FIG/'calibration'/f'view20_{k}_{pref}.jpg',overlay)
def contact():
    r=read(RUNS/'b20/run.json')
    w,h=512,384;gap=20;pad=50
    fonts=['C:/Windows/Fonts/msyhbd.ttc','C:/Windows/Fonts/consola.ttf']
    H1=ImageFont.truetype(fonts[0],44);H2=ImageFont.truetype(fonts[1],25);H3=ImageFont.truetype(fonts[0],23)
    for area in ['input','projection']:
        title='Insta360 X5   /   32 个输入视角' if area=='input' else 'MID-360   /   32 个视角的稀疏投影'
        out=Image.new('RGB',(w*4+gap*3+pad*2,8*(h+54)+pad*2+86+(108 if area!='input' else 0)),BG)
        dr=ImageDraw.Draw(out)
        dr.text((pad,pad-8),title,font=H1,fill='white')
        dr.text((out.width-pad,pad+12),'105440    |    1120 x 840    |    FOV 101 deg',anchor='rt',font=H2,fill='#c5d1d7')
        for i,v in enumerate(r['views']):
            n=v['name'];x=pad+(i%4)*(w+gap);y=pad+86+i//4*(h+54)
            f=POOL/'rgb'/(n+'.png') if area=='input' else FIG/'projection'/(n+'.jpg')
            im=Image.open(f).resize((w,h),Image.Resampling.LANCZOS)
            out.paste(im,(x,y))
            dr.text((x,y+h+9),n,font=H2,fill='white')
            text,col={'support':('支持','#cef988'),'test':('测试','#ffbe74'),'dev':('开发','#7fc3ee')}[v['role']]
            dr.text((x+w,y+h+10),text,font=H3,anchor='rt',fill=col)
        if area!='input':
            y=out.height-118
            dr.text((pad,y+1),'相机深度 Z  (m)',font=H3,fill='white')
            xx=pad+245;ww=out.width-pad-xx
            out.paste(Image.open(FIG/'depth_scale.jpg').resize((ww,25)),(xx,y))
            for u in [.45,1,2,3,4,5,6,7.5]:
                dr.text((xx+int((u-.45)/(7.5-.45)*ww),y+35),str(u),font=H2,anchor='mt',fill='white')
        out.save(FIG/(area+'_index.jpg'),quality=93,subsampling=0)
if __name__=='__main__':
    figures();contact()
    if '--raw' in sys.argv:cal()
