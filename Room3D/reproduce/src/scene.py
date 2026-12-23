"""Camera bookmarks and cutaways. These clipping rules affect only screenshots."""
from render import *
from evaluate import RUNS
import os,sys
ROOT=Path(os.environ.get('ROOM_OUT','outputs/Room3D'))
DEST=Path(os.environ.get('ROOM_FIG','work/design'))
BG=(16,26,33)
FILE={'A':'A_visual','B':'B_sparse','E':'E_expanded','R':'R_scan','H':'H_showcase'}
def get(code):
    if code=='D':return loadply(RUNS/'d20'/'cloud_survey.ply')
    return loadply(ROOT/'clouds'/(FILE[code]+'.ply'))
def cut(p,j):
    x,y,z=p.T
    if j>=6:return np.ones(len(x),bool)
    keep=(x>-.19)&(x<3.97)&(z>-.12)&(y>-.19)&(y<8.84)
    if j!=5: keep&=z<2.43
    if j in (0,3,5):keep &= (x<3.53)&(z<2.43 if j!=5 else z<3.48)
    if j in (1,2):keep &= x>.24
    if j in (0,1,5):keep &= y<8.07
    if j in (2,3):keep &= y>.32
    return keep
def camera(j):
    return [
        ([11,7.9,10],[1.83,4.,1.12],78,10.95),
        ([-8,8.,10],[1.97,4.,1.12],78,10.95),
        ([-9,.6,10],[1.95,4.42,1.12],78,10.95),
        ([11,.25,10],[1.85,4.42,1.12],78,10.95),
        ([1.88,4.27,11],[1.88,4.27,0],70,9.97),
        ([11,7.35,6.5],[1.86,3.96,1.67],78,10.85),
        ([3.30,4.24,1.77],[1.69,1.1,1.03],92,None),
        ([.58,.93,1.57],[1.92,4.55,1.12],87,None),
        ([.9,5.02,1.62],[2.48,7.62,.96],87,None),
        ([.52,7.94,1.62],[2.06,5.75,.85],95,None),
        ([2.2,4.58,1.37],[1.63,.4,1.11],90,None),
        ([3.05,1.03,1.82],[1.74,4.75,1.06],84,None),
        ([.65,6.81,1.5],[3.08,6.96,.83],94,None),
        ([3.24,7.78,1.55],[1.87,4.32,.98],99,None),
        ([3.07,4.47,1.75],[1.97,7.28,1.15],93,None),
        ([1.18,1.04,1.75],[2.4,2.92,.85],93,None),
        ([2.82,7.54,1.51],[.48,6.23,1.09],87,None),
        ([.50,4.21,1.44],[2.86,2.54,.9],90,None)][j]
def view(x,c,j,w,h,bg=BG,ss=2,edl=.28,radius=None):
    eye,tar,fov,orth=camera(j)
    up=(0,-1,0) if j==4 else (0,0,1)
    if j==4:up=(1,0,0)
    return render(x,c,eye,tar,w,h,fov,orth,up=up,radius=radius or (.012 if j<6 else .014),bg=bg,
          ss=ss,edl=edl,mask=cut(x,j) if j<6 else None)
def gallery(code,ids=range(18),size=(520,334),columns=3):
    x,c=get(code)
    w,h=size;ims=[]
    for j in ids:
        a=view(x,c,j,w,h,ss=1)
        cv2.putText(a,str(j),(6,24),0,.66,(0,180,255),2,16)
        ims.append(a)
    a=np.vstack([np.hstack(ims[k:k+columns]) for k in range(0,len(ims),columns)])
    cv2.imwrite(str(DEST/('guide'+code+'.jpg')),a)
if __name__=='__main__':
    for n in sys.argv[1:]:gallery(n)
