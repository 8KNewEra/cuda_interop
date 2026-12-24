// NVDEC の出力の面（YUV444P16・NV16・P216 など。9bit 以上は 16bit の上詰め）を layout_from_nvdec で読んだ RGBA が、
//   同じ値の CPU デコードのプレーン（yuv444p10 など）を読んだものと全画素同じか（GPU 不要）
#include "src/videoprocess/cpu/pixfmt_layout.h"
#include <cstdio>
#include <cstring>
#include <vector>
#include <random>
extern "C" {
#include <libavutil/pixfmt.h>
}
typedef std::vector<uint8_t> V;
int main(){ std::mt19937 g(1); const int W=66,H=34; long bad=0,n=0;
 struct C{int cpu,nv,depth,cw,ch;bool semi;}; 
 C cs[]={{AV_PIX_FMT_YUV444P,AV_PIX_FMT_YUV444P,8,0,0,false},{AV_PIX_FMT_YUV444P10LE,AV_PIX_FMT_YUV444P16LE,10,0,0,false},{AV_PIX_FMT_YUV444P12LE,AV_PIX_FMT_YUV444P16LE,12,0,0,false},
 {AV_PIX_FMT_YUV422P,AV_PIX_FMT_NV16,8,1,0,true},{AV_PIX_FMT_YUV422P10LE,AV_PIX_FMT_P216LE,10,1,0,true},{AV_PIX_FMT_YUV422P10LE,AV_PIX_FMT_P210LE,10,1,0,true},{AV_PIX_FMT_YUV422P12LE,AV_PIX_FMT_P216LE,12,1,0,true},{AV_PIX_FMT_YUV420P12LE,AV_PIX_FMT_P016LE,12,1,1,true}};
 for(auto&c:cs){ int B=c.depth>8?2:1, cw=W>>c.cw, ch=H>>c.ch, pitch=512; V a[3],b[3]; for(int p=0;p<3;p++){a[p].assign(pitch*H,0);b[p].assign(pitch*H,0);} 
  auto put=[&](V&v,int off,int val){ v[off]=val; if(B==2) v[off+1]=val>>8; };
  for(int p=0;p<3;p++) for(int y=0;y<(p?ch:H);y++) for(int x=0;x<(p?cw:W);x++){ int val=g()&((1<<c.depth)-1), m=B==2?val<<(16-c.depth):val; put(a[p],y*pitch+x*B,val); if(!p||!c.semi) put(b[p],y*pitch+x*B,m); else put(b[1],y*pitch+(2*x+p-1)*B,m);} 
  PlaneLayout A,N; size_t rb[3]; if(!layout_from_pixfmt(c.cpu,W,H,A,rb)||!layout_from_nvdec(c.nv,c.depth,W,H,N)){printf("layout NG %d\n",c.nv);bad++;continue;}
  PlanePtrs pa,pb; for(int p=0;p<3;p++){pa.p[p]=a[p].data();pb.p[p]=b[p].data();pa.pitch[p]=pb.pitch[p]=pitch;}
  if(A.wants16()!=N.wants16()) bad++;
  for(int full:{0,1}){ YuvCoef k=makeYuvCoef(YUVMAT_BT709,full,N.c[0].depth); for(int y=0;y<H;y++)for(int x=0;x<W;x++){n++; if(A.wants16()){auto u=pl_pixel_rgba16(pa,A,x,y,k),v=pl_pixel_rgba16(pb,N,x,y,k); bad+=memcmp(&u,&v,8)!=0;} else {auto u=pl_pixel_rgba8(pa,A,x,y,k),v=pl_pixel_rgba8(pb,N,x,y,k); bad+=memcmp(&u,&v,4)!=0;}}}
 }
 printf("%ld 画素、違い %ld\n",n,bad); }
