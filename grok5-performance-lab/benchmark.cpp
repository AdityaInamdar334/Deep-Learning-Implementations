#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cassert>
#include <string>

using Clock=std::chrono::steady_clock;
#if defined(__GNUC__) || defined(__clang__)
#define NOINLINE __attribute__((noinline))
#else
#define NOINLINE
#endif
// Both compute exactly the same float operations. Disable FMA contraction when compiling.
NOINLINE void first(const float* __restrict a, float* __restrict tmp, size_t n) {
    for(size_t i=0;i<n;++i) tmp[i]=a[i]*1.25f+0.125f;
}
NOINLINE void second(const float* __restrict tmp, float* __restrict out, size_t n) {
    for(size_t i=0;i<n;++i) out[i]=tmp[i]*0.75f-0.25f;
}
NOINLINE void fused(const float* __restrict a, float* __restrict out, size_t n) {
    for(size_t i=0;i<n;++i) {float x=a[i]*1.25f+0.125f;out[i]=x*0.75f-0.25f;}
}
NOINLINE void copy_reference(const float* __restrict a, float* __restrict out, size_t n) {
    for(size_t i=0;i<n;++i) out[i]=a[i];
}
template<class F> double timed(F f){auto begin=Clock::now();f();return std::chrono::duration<double>(Clock::now()-begin).count();}
double median(std::vector<double> x){std::sort(x.begin(),x.end());return x[x.size()/2];}
int main(int argc,char**argv){
    size_t n=argc>1?std::stoull(argv[1]):16777216; int repeats=argc>2?std::stoi(argv[2]):15;
    if(n==0||repeats<3||repeats%2==0){std::fprintf(stderr,"Pass N>0 and odd repeats>=3\n");return 2;}
    std::vector<float> a(n),tmp(n),out(n),ref(n);
    for(size_t i=0;i<n;++i)a[i]=float(i%4096)/4096.f;
    first(a.data(),tmp.data(),n);second(tmp.data(),ref.data(),n);fused(a.data(),out.data(),n);
    float maxerr=0;for(size_t i=0;i<n;++i)maxerr=std::max(maxerr,std::abs(out[i]-ref[i]));
    if(maxerr!=0){std::fprintf(stderr,"Mismatch: %g\n",maxerr);return 1;}
    std::vector<double> x,y,c; volatile double sink=0;
    for(int j=0;j<repeats;++j){
        auto base=[&]{x.push_back(timed([&]{first(a.data(),tmp.data(),n);second(tmp.data(),out.data(),n);}));sink+=out[(j*104729ULL)%n];};
        auto opt=[&]{y.push_back(timed([&]{fused(a.data(),out.data(),n);}));sink+=out[(j*104729ULL)%n];};
        if(j%2==0){base();opt();}else{opt();base();}
        c.push_back(timed([&]{copy_reference(a.data(),out.data(),n);}));sink+=out[(j*104729ULL)%n];
    }
    double b=median(x),f=median(y),cp=median(c);
    std::printf("{\n  \"n\": %zu, \"repeats\": %d, \"max_abs_error\": %.9g,\n  \"baseline_ms\": %.6f, \"fused_ms\": %.6f, \"copy_ms\": %.6f,\n  \"speedup\": %.6f, \"baseline_logical_GBps\": %.6f, \"fused_logical_GBps\": %.6f, \"copy_logical_GBps\": %.6f\n}\n",n,repeats,maxerr,b*1000,f*1000,cp*1000,b/f,16.0*n/b/1e9,8.0*n/f/1e9,8.0*n/cp/1e9);
    return sink==123456789.0;
}
