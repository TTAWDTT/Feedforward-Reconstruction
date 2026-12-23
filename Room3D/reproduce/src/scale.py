"""Secondary checks in a common rigid coordinate frame; no scale fit.
Compare areas of the six room faces and table, in broad predeclared regions.
Report modal coordinates and median deviations rather than extrema of the cloud.
"""
import os,sys
from pathlib import Path
from render import loadply
from capture import read,save
import numpy as np
from scipy.ndimage import gaussian_filter1d
def peak(x,y,z,j,region):
    a=(x,y,z)[j][region];assert len(a)>150
    h,b=np.histogram(a,np.arange(-2.,11.,.005))
    p=b[gaussian_filter1d(h.astype(float),7).argmax()]+.0025
    for w in (.14,.11,.09):
        selected=a[abs(a-p)<w]
        p=np.median(selected)
    return dict(center_m=p,mad_m=np.median(abs(selected-p)),candidates=len(a),points=len(selected))
def measure(p):
    x,y,z=p.T
    side=(y>1)&(y<6.9)&(z>1.3)&(z<2.85)
    wide=(x>.45)&(x<3.35)
    floor=wide&(y>.45)&(y<7.8)
    table=(x>1.35)&(x<2.48)&(y>1.7)&(y<3.95)
    regions=[('left',0,side&(x<.55)),('right',0,side&(x>3.15)),
             ('front',1,wide&(z>2.2)&(z<3.1)&(y<.5)),
             ('window_header',1,wide&(z>3.39)&(z<3.75)&(y>7.6)),
             ('floor',2,floor&(z<.3)),('ceiling',2,floor&(z>3.57)),
             ('table',2,table&(z>.55)&(z<.97))]
    faces={key:peak(x,y,z,k,reg) for key,k,reg in regions}
    def diff(a,b):return faces[a]['center_m']-faces[b]['center_m']
    return dict(planes=faces,spans_m=dict(width=diff('right','left'),to_header=diff('window_header','front'),
                 height=diff('ceiling','floor'),table=diff('table','floor')))
if __name__=='__main__':
    out=Path(sys.argv[1]);values={}
    for p in sys.argv[2:]:
        a=loadply(p)[0]
        values[Path(p).stem]=measure(a)
        print(Path(p).stem,values[Path(p).stem]['spans_m'])
    save(out,values)
