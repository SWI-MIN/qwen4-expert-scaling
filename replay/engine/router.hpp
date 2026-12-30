// Isolated Qwen4 research library. ABI unchanged, stock path when Q4_ROUTE is absent.
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <algorithm>
namespace q4route {
constexpr int width=32, rows=80, hist=rows*width, samples=128;
constexpr int table=hist*2, size=table+rows*samples*25;
static double * memory() {
    static double * ptr=[](){
        int fd=::open(std::getenv("Q4_ROUTE"),O_RDWR);
        GGML_ASSERT(fd>=0 && lseek(fd,0,SEEK_END)==size*8);
        void * v=mmap(nullptr,size*8,PROT_READ|PROT_WRITE,MAP_SHARED,fd,0);
        close(fd); GGML_ASSERT(v!=MAP_FAILED);
        return static_cast<double *>(v);
    }();
    return ptr;
}
static uint64_t mix(uint64_t x){
    x += 0x9e3779b97f4a7c15ULL;
    x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL;
    x=(x^(x>>27))*0x94d049bb133111ebULL;
    return x^(x>>31);
}
static int select_k(const float * w,int l,int u,int mode,double h,const double * t,uint64_t pos){
    const double threshold=t[26];
    if(mode==1){
        double s=0; for(int j=0;j<u;j++){s+=w[j];if(j+1>=l && s>=threshold)return j+1;}
    }else if(mode==2){
        for(int j=l;j<u;j++)if(w[j]<threshold*w[7])return j;
    }else if(mode==3){
        return std::clamp(int(std::floor((h-t[27])/std::max(0.02,t[28])*(u-l)/4+(l+u)/2.0+threshold+0.5)),l,u);
    }else if(mode==4){
        for(int j=l;j<u;j++)if((w[j-1]-w[j])>=threshold*std::max(w[j-1],1e-30f))return j;
    }else if(mode==5){
        double v=(mix(pos)>>11)*0x1.0p-53;
        for(int j=l;j<u;j++)if(v<t[j])return j;
    }
    return u;
}
static void route(ggml_tensor * dst,const ggml_tensor * a,const ggml_tensor * b,int ith,int,void * user){
    if(ith)return;
    const int row=(int)(intptr_t)user;
    const int u=a->ne[0], nt=a->ne[1];
    double * mem=memory(), * ctr=mem+row*width;
    const double * t=mem+hist+row*width;
    const int mode=int(t[29]),l=int(t[25]);
    GGML_ASSERT(row>=0 && row<80 && u<=24 && l>=8 && l<=u && b->ne[0]==256);
    GGML_ASSERT(a->type==GGML_TYPE_F32 && b->type==GGML_TYPE_F32 && dst->type==GGML_TYPE_F32);
    const bool alpha=std::getenv("Q4_TOKEN_ALPHA") && std::getenv("Q4_TOKEN_ALPHA")[0]=='1';
    for(int n=0;n<nt;n++){
        auto normalized=(const float *)((const char *)a->data+a->nb[1]*n);
        auto p=(const float *)((const char *)b->data+b->nb[1]*n);
        auto d=(float *)((char *)dst->data+dst->nb[1]*n);
        double h=0;
        // Softmax max probability / normalized maximum recovers the mass
        // of Top-U (Top-8 with alpha). Preserve relative order and ties.
        float w[24];
        double mass=1.0;
        if(mode==0 || mode==1 || mode==3) {
            const double mx=*std::max_element(p,p+256);
            double z=0, moment=0;
            for(int j=0;j<256;j++) {
                const double delta=double(p[j])-mx, v=std::exp(delta);
                z+=v;
                moment+=delta*v;
            }
            h=std::log(z)-moment/z;
            mass=1.0/(z*normalized[0]);
            if(!std::isfinite(mass) || !std::isfinite(h) || mass<=0 || mass>1.0001)ctr[27]++;
        }
        for(int j=0;j<u;j++)w[j]=float(normalized[j]*mass);
        uint64_t idx=(uint64_t)ctr[25];
        const uint64_t key=((uint64_t)t[30]<<32)^((uint64_t)row<<48)^idx;
        int k=select_k(w,l,u,mode,h,t,key);
        double sum=1.0;
        if(k<u && !alpha) {
            sum=0;
            for(int j=0;j<k;j++)sum+=normalized[j];
            GGML_ASSERT(sum>0);
        }
        ctr[k]++;ctr[25]++;ctr[26]+=k;
        for(int j=0;j<u;j++){
            if(!std::isfinite(w[j]) || (j>0 && w[j]>w[j-1]+1e-6f)) ctr[27]++;
            d[j]=j>=k ? 0.0f : (k==u || alpha ? normalized[j] : float(normalized[j]/sum));
        }
        if(mode==0){
            int s=idx<samples?int(idx):int(mix(key)%(idx+1));
            if(s<samples){
                auto sample=mem+table+(row*samples+s)*25;
                for(int j=0;j<u;j++)sample[j]=w[j];
                sample[24]=h;
            }
        }
    }
}
// For decode only, forward -1 to both cache passes for dropped experts.
// Cache lookup still considers U. Multi-token prefill uses weighted masking.
static void skip(ggml_tensor * dst,const ggml_tensor * a,const ggml_tensor * w,int ith,int,void * user){
    if(ith)return;
    GGML_ASSERT(a->type==GGML_TYPE_I32 && w->type==GGML_TYPE_F32 && a->ne[1]==1);
    auto out=(int32_t *)dst->data;
    auto ids=(const int32_t *)a->data;
    auto weights=(const float *)w->data;
    double * ctr=memory()+((int)(intptr_t)user+40)*width;
    for(int j=0;j<a->ne[0];j++){
        out[j]=weights[j]>0?ids[j]:-1;
        if(out[j]>=0)ctr[28]++;
        if(ids[j]>=0)ctr[29]++;
    }
}
}

