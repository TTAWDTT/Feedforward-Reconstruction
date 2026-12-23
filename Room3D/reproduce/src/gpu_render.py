"""Local OpenGL point renderer. Real vertices, depth buffer and eye-dome shading.
No textures pasted onto the view and no image inpainting. Used for stills and video.
"""
from scene import *
from plates import FIG,jpg
import moderngl as gl
import time
vert="""#version 330
uniform mat3 basis;
uniform vec3 eye;
uniform vec2 halfScreen;
uniform float focal;
uniform bool ortho;
uniform float rad;
uniform vec3 lower;
uniform vec3 upper;
in vec3 in_pos;
in vec3 in_col;
out vec3 col;
out float z;
out float pr;
void main() {
  vec3 d=basis*(in_pos-eye);
  if (d.z<0.09 || any(lessThan(in_pos,lower)) || any(greaterThan(in_pos,upper))) {
    gl_Position=vec4(4.,4.,4.,1.);gl_PointSize=1.;return;
  }
  float w=ortho?1.:d.z;
  // Points do not need perspective interpolation. Keep W=1 for all drivers.
  gl_Position=vec4(d.xy*focal/(halfScreen*w),d.z/20.-1.,1.);
  gl_PointSize=clamp(2.*rad*focal/w,1.4,34.0);
  pr=gl_PointSize*.5*w/focal;
  col=in_col;
  z=d.z;
}
"""
frag="""#version 330
in vec3 col;
in float z;
in float pr;
out vec4 out_color;
void main() {
 vec2 a=gl_PointCoord*2.-1.;
 float r=dot(a,a);
 if(r>1.) discard;
 gl_FragDepth=(z-pr*.72*sqrt(1.-r))/40.;
 out_color=vec4(col,1.);
}
"""
blit="""#version 330
out vec2 uv;
void main() {
 vec2 t=vec2(gl_VertexID==1?2.:0.,gl_VertexID==2?2.:0.);
 gl_Position=vec4(t*2.-1.,0.,1.);uv=t;
}
"""
shade="""#version 330
uniform sampler2D buf;
uniform sampler2D dep;
uniform vec2 tex;
uniform vec3 bg;
uniform float strength;
uniform bool vignette;
uniform bool cutout;
uniform bool light;
in vec2 uv;
out vec4 out_color;
const vec2 dir[8]=vec2[](vec2(1,0),vec2(-1,0),vec2(0,1),vec2(0,-1),vec2(.707,.707),vec2(-.707,.707),vec2(.707,-.707),vec2(-.707,-.707));
void main() {
 vec3 x=texture(buf,uv).rgb;
 float z=texture(dep,uv).r*40.;
 float shade=0.;
 float edge=0.;
 if(z>39.9){
   vec3 back=bg;
   if(vignette)back+=vec3(.049,.065,.077)*max(0.,1.-pow(length((uv-.5)*1.52),.9));
   out_color=vec4(back,cutout?0.:1.);return;
 }
 vec3 avg=x*2.;
 float n=2.;
 for (int i=0;i<8;i++) {
   vec2 pt=uv+tex*dir[i]*1.25;
   float d=z-40.*texture(dep,pt).r;
   shade+=smoothstep(.004,.15,d);
   vec3 col=texture(buf,pt).rgb;
   float k=1.-smoothstep(.006,.033,abs(d));
   avg+=k*col;n+=k;
   float q=z-40.*texture(dep,uv+tex*dir[i]*6.).r;
   edge+=smoothstep(.045,.36,q);
 }
 x=mix(x,avg/n,.44);
 float occlusion=clamp(.165*shade+.07*edge,0.,1.);
 x*=1.-strength*occlusion;
 if(light) {
   float l=dot(x,vec3(.299,.587,.114));
   x=mix(vec3(l),x,1.045);
   x=clamp(x*1.046-.006,0.,1.);
 }
 if(vignette)x*=1.-.2*dot(uv-.5,uv-.5);
 out_color=vec4(x,1.);
}
"""
def planes(j):
    lo=[-40.,-40.,-40.];hi=[40.,40.,40.]
    if j<6:
        lo=[-.19,-.19,-.12];hi=[3.97,8.84,2.43]
        if j in (0,3,5):hi[0]=3.53
        if j in (1,2):lo[0]=.24
        if j in (0,1,5):hi[1]=8.07
        if j in (2,3):lo[1]=.32
        if j==5:hi[2]=3.48
    return lo,hi
class Viewer:
    def __init__(self,w=1920,h=1080,ss=1.5):
        self.width=w;self.height=h;self.w=round(w*ss);self.h=round(h*ss)
        self.ctx=g=gl.create_standalone_context(require=330)
        self.p=g.program(vertex_shader=vert,fragment_shader=frag)
        self.sh=g.program(vertex_shader=blit,fragment_shader=shade)
        self.tri=g.vertex_array(self.sh,[])
        size=(self.w,self.h)
        self.color=g.texture(size,4,dtype='f1');self.depth=g.depth_texture(size)
        self.depth.compare_func='';self.depth.filter=(gl.NEAREST,gl.NEAREST)
        self.color.repeat_x=self.color.repeat_y=self.depth.repeat_x=self.depth.repeat_y=False
        self.fb=g.framebuffer([self.color],self.depth)
        self.target=g.simple_framebuffer(size,components=4)
        self.loaded={}
    def load(self,code):
        if code not in self.loaded:
            x,c=get(code)
            self.loaded[code]=self.ctx.vertex_array(self.p,[(self.ctx.buffer(x.astype('f',copy=False).tobytes()),'3f','in_pos'),
                        (self.ctx.buffer(c.tobytes()),'3f1','in_col')])
        return self.loaded[code]
    def show(self,code,cam,cut=6,bg=BG,up=(0,0,1),strength=.33,radius=None,film=False,alpha=False,limits=None,light=True):
        eye,tar,hfov,ortho=cam
        if cut==4:up=(1,0,0)
        z=unit(np.subtract(tar,eye));right=unit(np.cross(z,up));u=np.cross(right,z)
        f=self.w/(ortho if ortho else 2*np.tan(np.radians(hfov/2)))
        va=self.load(code)
        g=self.ctx;self.fb.use();self.fb.clear(depth=1.)
        g.enable_only(gl.DEPTH_TEST|gl.PROGRAM_POINT_SIZE)
        p=self.p
        p['basis'].write(np.stack([right,u,z],axis=1).astype('f').tobytes())
        lo,hi=planes(cut) if limits is None else limits
        for k,v in dict(eye=tuple(eye),focal=float(f),ortho=bool(ortho),lower=lo,upper=hi,
          halfScreen=(self.w*.5,self.h*.5),rad=radius or (.011 if ortho else .014)).items():p[k].value=v
        va.render(mode=gl.POINTS)
        self.target.use()
        g.enable_only(0)
        self.color.use(location=0);self.depth.use(location=1)
        for k,v in dict(buf=0,dep=1,tex=(1/self.w,1/self.h),bg=tuple(b/255. for b in bg),
            vignette=film,strength=strength,cutout=alpha,light=light).items():self.sh[k].value=v
        self.tri.render(mode=gl.TRIANGLES,vertices=3)
        rgb=np.frombuffer(self.target.read(components=4,alignment=1),dtype='u1').reshape(self.h,self.w,4)[::-1]
        if alpha:a=rgb[:,:,[2,1,0,3]]
        else:a=rgb[:,:,2::-1]
        if self.width==self.w:return np.ascontiguousarray(a)
        return cv2.resize(a,(self.width,self.height),interpolation=cv2.INTER_AREA)
def stills():
    g=Viewer(2048,1312,1.5)
    print(g.ctx.info['GL_RENDERER'],flush=True)
    directory=FIG/'renders'
    t=time.time()
    for n in ('B','A','R','H','E'):
        for j in [0,1,3,4,6,7,10,11,12,13,14,17]:
            a=g.show(n,camera(j),j)
            jpg(directory/f'{n}_{j:02d}.jpg',a,94)
        print(n,round(time.time()-t,2),flush=True)
if __name__=='__main__':stills()
