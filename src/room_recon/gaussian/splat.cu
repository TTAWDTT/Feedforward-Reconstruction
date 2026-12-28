// Project-specific pinhole Gaussian compositor, float32, front-to-back.
#include <cuda_runtime.h>
#include <stdint.h>
#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C" __attribute__((visibility("default")))
#endif
constexpr int B=16;
struct G {float u,v,a,b,c,o,r,g,k,z;};
__global__ void emit(const G* gs,int n,int w,int h,int* counts,long long *keys,int* ids){
 int i=blockIdx.x*256+threadIdx.x;if(i>=n)return;
 G g=gs[i];float det=fmaxf(1e-12f,g.a*g.c-g.b*g.b);
 float f=2*logf(fmaxf(g.o*255.f,1.f))/det;
 float rx=fminf(sqrtf(f*g.c),160.f),ry=fminf(sqrtf(f*g.a),160.f);
 int x0=max(0,__float2int_rd((g.u-rx)/B)),x1=min(w-1,__float2int_rd((g.u+rx)/B));
 int y0=max(0,__float2int_rd((g.v-ry)/B)),y1=min(h-1,__float2int_rd((g.v+ry)/B));
 if(!keys){counts[i]=max(0,x1-x0+1)*max(0,y1-y0+1);return;}
 int j=i?counts[i-1]:0;
 for(int y=y0;y<=y1;y++)for(int x=x0;x<=x1;x++){
   keys[j]=((long long)(y*w+x)<<32)|__float_as_uint(g.z);
   ids[j++]=i;
 }
}
__global__ void indexer(const long long *keys,int n,int2* spans){
 int i=blockIdx.x*256+threadIdx.x;if(i>=n)return;
 int t=keys[i]>>32;
 if(!i||int(keys[i-1]>>32)!=t)spans[t].x=i;
 if(i+1==n||int(keys[i+1]>>32)!=t)spans[t].y=i+1;
}
template<bool BW> __global__ void composite(const G* gs,const int* ids,const int2* spans,int w,int h,float4* image,const float4* grad,G* dg,float* alpha_out){
 __shared__ G batch[256];__shared__ int ix[256];
 int x=blockIdx.x*B+threadIdx.x%B, y=blockIdx.y*B+threadIdx.x/B;
 int2 q=spans[blockIdx.y*gridDim.x+blockIdx.x];
 int p=y*w+x;bool valid=x<w&&y<h;
 float T=valid?1.f:0.f;
 float4 col={0,0,0,0},out={0,0,0,0},up={0,0,0,0};
 if(BW&&valid){out=image[p];up=grad[p];}
 for(int s=q.x;s<q.y;s+=256){
   if(__syncthreads_count(T>.0005f)==0)break;
   int j=s+threadIdx.x;
   if(j<q.y){int i=ids[j];ix[threadIdx.x]=i;batch[threadIdx.x]=gs[i];}
   __syncthreads();
   for(int t=0;t<min(256,q.y-s)&&T>.0005f;t++){
     G g=batch[t];float u=x-g.u,v=y-g.v;
     float du=g.a*u+g.b*v,dv=g.c*v+g.b*u;
     float d=.5f*(du*u+dv*v);if(d>5.55f)continue;
     float e=__expf(-d),a=g.o*e;if(a<.0039215686f)continue;
     float wgt=T*a;
     col.x+=wgt*g.r;col.y+=wgt*g.g;col.z+=wgt*g.k;col.w+=wgt*g.z;
     if(BW){
       G* vout=dg+ix[t];
       float inv=1.f/(1.f-a);
       float da=(T*g.r-(out.x-col.x)*inv)*up.x+(T*g.g-(out.y-col.y)*inv)*up.y
          +(T*g.k-(out.z-col.z)*inv)*up.z+(T*g.z-(out.w-col.w)*inv)*up.w;
       float dl=da*a;
       atomicAdd(&vout->r,wgt*up.x);atomicAdd(&vout->g,wgt*up.y);atomicAdd(&vout->k,wgt*up.z);
       atomicAdd(&vout->z,wgt*up.w);atomicAdd(&vout->o,da*e);
       atomicAdd(&vout->u,dl*du);atomicAdd(&vout->v,dl*dv);
       atomicAdd(&vout->a,-.5f*dl*u*u);atomicAdd(&vout->b,-dl*u*v);atomicAdd(&vout->c,-.5f*dl*v*v);
     }
     T*=1.f-a;
   }
 }
 if(!BW&&valid){
   image[p]=col;
   if(alpha_out)alpha_out[p]=1.f-T;
 }
}
API int bins(int n,int w,int h,G* data,int* counts,long long* keys,int* ids,cudaStream_t stream){
 if(n)emit<<<(n+255)/256,256,0,stream>>>(data,n,(w+15)/16,(h+15)/16,counts,keys,ids);
 return cudaGetLastError();
}
API int mix(int n,int w,int h,G* data,long long* keys,int* ids,int2* span,float4* out,float4* grad,G* dg,cudaStream_t stream){
 dim3 grid((w+15)/16,(h+15)/16);
 if(grad)composite<true><<<grid,256,0,stream>>>(data,ids,span,w,h,out,grad,dg,nullptr);
 else{
   if(n)indexer<<<(n+255)/256,256,0,stream>>>(keys,n,span);
   composite<false><<<grid,256,0,stream>>>(data,ids,span,w,h,out,nullptr,nullptr,nullptr);
 }
 return cudaGetLastError();
}
API int mix_alpha(int n,int w,int h,G* data,long long* keys,int* ids,int2* span,float4* out,float* alpha_out,cudaStream_t stream){
 dim3 grid((w+15)/16,(h+15)/16);
 if(n)indexer<<<(n+255)/256,256,0,stream>>>(keys,n,span);
 composite<false><<<grid,256,0,stream>>>(data,ids,span,w,h,out,nullptr,nullptr,alpha_out);
 return cudaGetLastError();
}
template<bool BW> __global__ void composite_normal(const G* gs,const float* gn,const int* ids,const int2* spans,int w,int h,float4* image,float4* norm_alpha,const float4* grad_out,const float4* grad_norm,G* dg,float* dgn){
 __shared__ G batch[256];__shared__ float3 nbatch[256];__shared__ int ix[256];
 int x=blockIdx.x*B+threadIdx.x%B, y=blockIdx.y*B+threadIdx.x/B;
 int2 q=spans[blockIdx.y*gridDim.x+blockIdx.x];
 int p=y*w+x;bool valid=x<w&&y<h;
 float T=valid?1.f:0.f;
 float4 col={0,0,0,0},out={0,0,0,0},up={0,0,0,0};
 float3 n_col={0,0,0};
 float4 n_out={0,0,0,0},up_n={0,0,0,0};
 if(BW&&valid){
   out=image[p];n_out=norm_alpha[p];
   if(grad_out)up=grad_out[p];
   if(grad_norm)up_n=grad_norm[p];
 }
 for(int s=q.x;s<q.y;s+=256){
   if(__syncthreads_count(T>.0005f)==0)break;
   int j=s+threadIdx.x;
   if(j<q.y){
     int i=ids[j];ix[threadIdx.x]=i;batch[threadIdx.x]=gs[i];
     size_t ni=(size_t)i*3;
     nbatch[threadIdx.x]=make_float3(gn[ni],gn[ni+1],gn[ni+2]);
   }
   __syncthreads();
   for(int t=0;t<min(256,q.y-s)&&T>.0005f;t++){
     G g=batch[t];float u=x-g.u,v=y-g.v;
     float du=g.a*u+g.b*v,dv=g.c*v+g.b*u;
     float d=.5f*(du*u+dv*v);if(d>5.55f)continue;
     float e=__expf(-d),a=g.o*e;if(a<.0039215686f)continue;
     float wgt=T*a;
     float3 nv=nbatch[t];
     col.x+=wgt*g.r;col.y+=wgt*g.g;col.z+=wgt*g.k;col.w+=wgt*g.z;
     n_col.x+=wgt*nv.x;n_col.y+=wgt*nv.y;n_col.z+=wgt*nv.z;
     if(BW){
       int idx=ix[t];
       G* vout=dg+idx;
       float inv=1.f/(1.f-a);
       float da=(T*g.r-(out.x-col.x)*inv)*up.x+(T*g.g-(out.y-col.y)*inv)*up.y
          +(T*g.k-(out.z-col.z)*inv)*up.z+(T*g.z-(out.w-col.w)*inv)*up.w
          +(T*nv.x-(n_out.x-n_col.x)*inv)*up_n.x+(T*nv.y-(n_out.y-n_col.y)*inv)*up_n.y
          +(T*nv.z-(n_out.z-n_col.z)*inv)*up_n.z+((1.f-n_out.w)*inv)*up_n.w;
       float dl=da*a;
       atomicAdd(&vout->r,wgt*up.x);atomicAdd(&vout->g,wgt*up.y);atomicAdd(&vout->k,wgt*up.z);
       atomicAdd(&vout->z,wgt*up.w);atomicAdd(&vout->o,da*e);
       atomicAdd(&vout->u,dl*du);atomicAdd(&vout->v,dl*dv);
       atomicAdd(&vout->a,-.5f*dl*u*u);atomicAdd(&vout->b,-dl*u*v);atomicAdd(&vout->c,-.5f*dl*v*v);
       if(dgn){
         float* nout=dgn+(size_t)idx*3;
         atomicAdd(nout+0,wgt*up_n.x);atomicAdd(nout+1,wgt*up_n.y);atomicAdd(nout+2,wgt*up_n.z);
       }
     }
     T*=1.f-a;
   }
 }
 if(!BW&&valid){
   image[p]=col;
   norm_alpha[p]=make_float4(n_col.x,n_col.y,n_col.z,1.f-T);
 }
}
API int mix_normal(int n,int w,int h,G* data,float* gn,long long* keys,int* ids,int2* span,float4* out,float4* norm_alpha,float4* grad_out,float4* grad_norm,G* dg,float* dgn,cudaStream_t stream){
 dim3 grid((w+15)/16,(h+15)/16);
 if(grad_out||grad_norm)composite_normal<true><<<grid,256,0,stream>>>(data,gn,ids,span,w,h,out,norm_alpha,grad_out,grad_norm,dg,dgn);
 else{
   if(n)indexer<<<(n+255)/256,256,0,stream>>>(keys,n,span);
   composite_normal<false><<<grid,256,0,stream>>>(data,gn,ids,span,w,h,out,norm_alpha,nullptr,nullptr,nullptr,nullptr);
 }
 return cudaGetLastError();
}
