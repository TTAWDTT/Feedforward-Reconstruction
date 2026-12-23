"""Align only the first camera for shared viewpoints. No change of scale."""
from cloud import *
def anchor(name,idx=0):
    d=RUNS/name;r=read(d/'run.json')
    p=np.array(read(CACHE/'survey/lidar_poses.json')[r['views'][idx]['name']])
    cam=np.load(d/'result.npz')['camera_poses'][idx]
    return p@np.linalg.inv(cam)
def load_world(name,suffix=''):
    d=RUNS/name
    x,c=loadply(d/f'cloud{suffix}.ply')
    B=anchor(name).astype('f')
    return x@B[:3,:3].T+B[:3,3],c
def preview(name,suffix=''):
    x,c=load_world(name,suffix)
    print(name,len(x),np.percentile(x,[1,99],axis=0))
    scene=[([8,7.6,8],[1.9,4.12,.9],79,10.5,(x[:,0]<3.5)&(x[:,1]<8.28)&(x[:,2]<2.55)),
        ([1.88,4.2,11],[1.88,4.2,0],69,11.,x[:,2]<2.3),
        ([3.35,4.6,1.7],[1.65,1.4,1.05],89,None,(x[:,1]<4.8)),
        ([.52,1.13,1.6],[2,4.1,1.0],94,None,(x[:,1]>.9))]
    for j,(eye,tar,fov,ortho,mask) in enumerate(scene):
        up=(0,0,1) if j!=1 else (1,0,0)
        a=render(x,c,eye,tar,900,510,fov,ortho,up=up,radius=.015,mask=mask,bg=(24,32,42))
        cv2.imwrite(f'work/{name}{suffix}_{j}.jpg',a)
if __name__=='__main__':
    for name in sys.argv[1:]:preview(name)
