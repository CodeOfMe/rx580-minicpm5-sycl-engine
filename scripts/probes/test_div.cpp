#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cmath>
#include <random>
static inline uint32_t f32_bits(float x){uint32_t b;std::memcpy(&b,&x,4);return b;}
static inline float f32_from_u32_bits(uint32_t b){float x;std::memcpy(&x,&b,4);return x;}
static inline bool f32_is_finite(float x){return (f32_bits(x)&0x7f800000u)!=0x7f800000u;}
static inline float f32_next_toward(float x,int dir){uint32_t u=f32_bits(x);if((u&0x7fffffffu)==0u)return f32_from_u32_bits((dir>0?0u:0x80000000u)|1u);if((u&0x7f800000u)==0x7f800000u)return x;const bool pos=(u>>31)==0;if(pos)u=(dir>0)?(u+1u):(u-1u);else u=(dir>0)?(u-1u):(u+1u);return f32_from_u32_bits(u);}
static inline float old_div(float a,float b){if(!f32_is_finite(a)||!f32_is_finite(b)||b==0.0f||a==0.0f)return a/b;float q=(float)((double)a/(double)b);if(!f32_is_finite(q)||q==0.0f)return q;const int sgnb=(b<0.0f)?-1:1;for(int step=0;step<32;++step){const double rem=(double)a-(double)q*(double)b;if(rem==0.0)return q;const int dir=(rem>0.0)?sgnb:-sgnb;const float qn=f32_next_toward(q,dir);const double remn=(double)a-(double)qn*(double)b;if(remn==0.0)return qn;const int dirn=(remn>0.0)?sgnb:-sgnb;if(dirn==dir){q=qn;continue;}const double m=((double)q+(double)qn)*0.5;const double diff=(double)a-m*(double)b;const int rel=(diff>0.0)?sgnb:(diff<0.0?-sgnb:0);if(rel==0)return (f32_bits(q)&1u)?qn:q;return ((rel>0)==(dir>0))?qn:q;}return q;}
static inline float new_div(float a,float b){
    if(!f32_is_finite(a)||!f32_is_finite(b)||b==0.0f||a==0.0f)return a/b;
    const double qd=(double)a/(double)b;
    float q=(float)qd;
    if(!f32_is_finite(q)||q==0.0f)return q;
    const int sgnb=(b<0.0f)?-1:1;
    const double rem=(double)a-(double)q*(double)b;
    if(rem==0.0)return q;
    const int dir=(rem>0.0)?sgnb:-sgnb;
    const float qn=f32_next_toward(q,dir);
    if(!f32_is_finite(qn)) return q; // overflow boundary; shouldn't happen for finite quotient
    const double mid=((double)q+(double)qn)*0.5;
    const double diff=(double)a-mid*(double)b;
    const int rel=(diff>0.0)?sgnb:(diff<0.0?-sgnb:0);
    if(rel==0)return (f32_bits(q)&1u)?qn:q;
    return ((rel>0)==(dir>0))?qn:q;
}
int main(){
 std::mt19937_64 rng(12345); int bad=0;
 auto check=[&](float a,float b){float x=old_div(a,b),y=new_div(a,b); if(f32_bits(x)!=f32_bits(y)){if(bad<10)printf("bad a=%08x b=%08x old=%08x new=%08x\n",f32_bits(a),f32_bits(b),f32_bits(x),f32_bits(y));bad++;}};
 for(int i=0;i<10000000;i++){
  uint32_t ua=rng(),ub=rng();
  // mix random bit patterns and values in moderate range
  float a=(i&1)?f32_from_u32_bits(ua):(float)((int32_t)(rng()%2000001)-1000000)/1000.0f;
  float b=(i&1)?f32_from_u32_bits(ub):(float)((int32_t)(rng()%2000001)-1000000)/1000.0f;
  if(!f32_is_finite(a)||!f32_is_finite(b)||b==0.0f||a==0.0f) continue;
  check(a,b); check(-a,b); check(a,-b); check(-a,-b);
 }
 // edge values
 float edges[]={0.0f,-0.0f,1.0f,-1.0f,1e-45f,-1e-45f,1e-38f,1e38f,3.4028234e38f,-3.4028234e38f,1.17549435e-38f,0.1f,0.2f,0.3f,1.0f/3.0f,16777215.0f,16777217.0f};
 for(float a:edges)for(float b:edges){ if(b==0.0f||!f32_is_finite(a)||!f32_is_finite(b))continue; check(a,b); }
 printf("bad=%d\n",bad); return bad?1:0;
}
