#include <sycl/sycl.hpp>
#include <cstdio>
#include <cstring>
#include <cstdint>
#include <vector>
static float ref(uint16_t h){
    uint32_t sign=(uint32_t)(h&0x8000u)<<16;
    uint32_t e=(h>>10)&0x1Fu,m=h&0x3FFu;
    uint32_t nbits=sign|(((e+112u)<<23)|(m<<13));
    float subv=(float)m*0x1.0p-24f; uint32_t sbits; std::memcpy(&sbits,&subv,4); sbits|=sign;
    uint32_t msub=(uint32_t)-(int)(e==0u);
    uint32_t minf=(uint32_t)-(int)(e==31u);
    uint32_t bits=(nbits&~(msub|minf))|(sbits&msub)|(((sign|0x7F800000u)|(m<<13))&minf);
    float f; std::memcpy(&f,&bits,4); return f;
}
int main(){
  std::vector<uint16_t> in(65536); std::vector<uint32_t> out(65536);
  for(int i=0;i<65536;i++) in[i]=(uint16_t)i;
  sycl::queue q{sycl::property::queue::in_order{}};
  uint16_t *di=sycl::malloc_device<uint16_t>(65536,q);
  uint32_t *do_=sycl::malloc_device<uint32_t>(65536,q);
  q.memcpy(di,in.data(),65536*2).wait();
  // use device buffer inside kernel
  q.parallel_for(sycl::range<1>(65536),[=](sycl::id<1> id){ int i=id[0]; uint16_t bits=di[i]; sycl::half h=sycl::bit_cast<sycl::half>(bits); float f=(float)h; uint32_t u; std::memcpy(&u,&f,4); do_[i]=u; }).wait();
  q.memcpy(out.data(),do_,65536*4).wait();
  int bad=0; int sub=0;
  for(int i=0;i<65536;i++){ float r=ref((uint16_t)i); uint32_t ru; std::memcpy(&ru,&r,4); if(ru!=out[i]){ if(bad<10) printf("bad %04x got %08x want %08x\n",i,out[i],ru); bad++; } }
  printf("bad=%d\n",bad);
  sycl::free(di,q); sycl::free(do_,q);
  return bad?1:0;
}
