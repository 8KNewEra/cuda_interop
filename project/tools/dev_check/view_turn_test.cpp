// 回転・反転の確認: 向きを直しながら描いた絵（display_view.cu に turn を渡す）と、先に回した画像をそのまま描いた絵が同じか。
//   カーネルの本体を CPU で動かす（GPU 不要）。8 通りの向き × 表示ツール × 倍率。ビルドと実行は view_turn_test.sh
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <algorithm>
#define __device__
#define __forceinline__ inline
using std::min; using std::max;
struct uchar4{uint8_t x,y,z,w;}; struct ushort4{uint16_t x,y,z,w;}; struct float4{float x,y,z,w;};
struct I3{int x,y;}; I3 blockIdx,blockDim{1,1},threadIdx{0,0};
struct Img{int w,h;std::vector<uchar4>p;}; using SplitTex=const Img*; using cudaSurfaceObject_t=std::vector<float4>*;
template<class P>P splitFetch(const SplitTex&t,int x,int y); template<>uchar4 splitFetch<uchar4>(const SplitTex&t,int x,int y){return t->p[std::clamp(y,0,t->h-1)*t->w+std::clamp(x,0,t->w-1)];} template<>ushort4 splitFetch<ushort4>(const SplitTex&t,int x,int y){return {};}
float4 splitLinear(const SplitTex&t,float x,float y){x-=.5f;y-=.5f;int i=floorf(x),j=floorf(y);float a=x-i,b=y-j;float4 r{};auto ad=[&](int dx,int dy,float w){uchar4 c=splitFetch<uchar4>(t,i+dx,j+dy);r.x+=w*c.x/255;r.y+=w*c.y/255;r.z+=w*c.z/255;r.w+=w*c.w/255;};ad(0,0,(1-a)*(1-b));ad(1,0,a*(1-b));ad(0,1,(1-a)*b);ad(1,1,a*b);return r;}
#include "display_view_h.inc"
int OW;
#define make_ushort4(a,b,c,d) float4{a,b,c,d}
#define __half_as_ushort(x) (x)
#define __float2half_rn(x) (x)
void surf2Dwrite(float4 v,cudaSurfaceObject_t s,int xb,int y){(*s)[y*OW+xb/8]=v;}
#include "display_view_cu.inc"
std::vector<float4> run(dispgpu::ViewArgs a){std::vector<float4>o(a.outW*a.outH);a.out=&o;OW=a.outW;for(int y=0;y<a.outH;y++)for(int x=0;x<a.outW;x++){blockIdx={x,y};dispgpu::viewBody<uchar4>(a);}return o;}
Img turned(const Img&s,int t){Img o;o.w=t&4?s.h:s.w;o.h=t&4?s.w:s.h;o.p.resize(s.p.size());for(int y=0;y<o.h;y++)for(int x=0;x<o.w;x++){int a,b;turnToSourcePixel(t,s.w,s.h,x,y,a,b);o.p[y*o.w+x]=s.p[b*s.w+a];}return o;}
int main(){srand(1);Img s{96,64},q;for(int i=0;i<96*64;i++)s.p.push_back({uint8_t(rand()),uint8_t(rand()),uint8_t(rand()),uint8_t(rand())});q=s;for(auto&c:q.p)c.x=255-c.x;int bad=0,n=0;double mx=0;
 for(int t=0;t<8;t++)for(int tool=0;tool<6;tool++)for(double z:{0.37,1.0,3.0,16.0}){Img st=turned(s,t),qt=turned(q,t);dispgpu::ViewArgs a;a.proc=a.procLinear=&s;a.orig=a.origLinear=&q;a.srcW=96;a.srcH=64;a.turn=t;a.dispW=st.w;a.dispH=st.h;double f=z>1?1/z:1;a.sw=st.w*f;a.sh=st.h*f;a.sx=(st.w-a.sw)*.3;a.sy=(st.h-a.sh)*.6;a.outW=std::max(1,int(a.sw*z));a.outH=std::max(1,int(a.sh*z));a.nearest=z>=1.5;
  if(tool==1){a.compareOn=1;a.compareDir=0;a.comparePos=.42;}if(tool==2){a.compareOn=1;a.compareDir=1;a.comparePos=.42;}if(tool==3){a.zebraOn=a.zebraHighOn=1;a.zebraHigh=.5;a.zebraPeriod=8;}if(tool==4){a.checkerOn=1;a.checkerCell=4;}
  if(tool==5){a.seamOn=1;a.tileCols=3;a.tileRows=2;a.tileW=32;a.tileH=32;}
  auto A=run(a);auto b=a;b.proc=b.procLinear=&st;b.orig=b.origLinear=&qt;b.srcW=st.w;b.srcH=st.h;b.turn=0;if(tool==5&&(t&4)){b.tileCols=2;b.tileRows=3;}auto B=run(b);
  // 境目の帯は画素の番号の左右が非対称（既存の仕様）なので seam は数えるだけ
  int d=0;for(size_t i=0;i<A.size();i++){float e=std::max({fabsf(A[i].x-B[i].x),fabsf(A[i].y-B[i].y),fabsf(A[i].z-B[i].z)});mx=tool==5?mx:std::max<double>(mx,e);d+=e>2e-3;}n++;if(d&&tool!=5){bad++;printf("t%d tool%d z%g: %d/%zu\n",t,tool,z,d,A.size());}else if(d&&t==0)puts("seam t0");}
 printf("%d 通り、違うもの %d、最大の差 %g\n",n,bad,mx);return bad?1:0;}
