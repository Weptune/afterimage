// Test double for machines without an NVIDIA GPU. Compiles the CUDA source as C++.
//   g++ -O3 -march=native -ffp-contract=off -fopenmp -shared -fPIC launch_emulator.cpp -o launch_emulator.so
// Each future runs its balls as fibers that switch at every shuffle, which gives
// the lockstep exchange of a warp. x86-64 System V only. Never used by the app.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#define __device__ static inline
#define __global__
struct Three{int x;};
static thread_local Three blockIdx,blockDim={1},threadIdx={0};
static inline float rsqrtf(float x){return 1.f/sqrtf(x);}
static inline int __ffs(int x){return __builtin_ffs(x);}

extern "C" void fiber_switch(void **from,void *to);
asm(R"(
.text
.globl fiber_switch
.hidden fiber_switch
fiber_switch:
  pushq %rbp; pushq %rbx; pushq %r12; pushq %r13; pushq %r14; pushq %r15
  movq %rsp,(%rdi)
  movq %rsi,%rsp
  popq %r15; popq %r14; popq %r13; popq %r12; popq %rbx; popq %rbp
  ret
)");
struct Warp{
    void *lane[8],*home;
    float value[2][8];
    int calls[8],current,n,done;
};
static thread_local Warp warp;
__attribute__((noinline)) static Warp *self(){return &warp;}
static void yield(){
    Warp *w=self();
    int me=w->current;
    if(++w->current==w->n)w->current=0;
    fiber_switch(&w->lane[me],w->lane[w->current]);
}
__attribute__((noinline)) static float __shfl_sync(unsigned,float x,int j,int){
    Warp *w=self();
    if(w->n==1)return x;
    int me=w->current,k=w->calls[me]++&1;
    w->value[k][me]=x;
    yield();
    return w->value[k][j];
}
#include "triangle_contact.cu"
#include "launch_screen.cu"

struct Args{const float *ball,*launch,*tree,*tri,*surface;float *pos;int *hit;
    int n,batch,ticks,leaves,count,items,source,floor,lanes;float g,mu,e;int plan;};
static thread_local const Args *job;
static void body(int i){
    const Args &a=*job;
    blockIdx.x=a.plan*a.lanes+i;
    launches(a.ball,a.launch,a.tree,a.tri,a.surface,a.pos,a.hit,a.n,a.batch,a.ticks,a.leaves,a.count,
             a.items,a.source,a.floor,a.lanes,a.g,a.mu,a.e);
}
static void entrypoint(){
    Warp *w=self();
    body(w->current);
    // All lanes issue the same shuffles, so they finish in the same round.
    w=self();
    int me=w->current;
    if(++w->done==w->n)fiber_switch(&w->lane[me],w->home);
    w->current=me+1;
    fiber_switch(&w->lane[me],w->lane[me+1]);
    __builtin_trap();
}
extern "C" void run(const float *ball,const float *launch,const float *tree,const float *tri,const float *surface,
    float *pos,int *hit,int n,int batch,int ticks,int leaves,int count,int items,int source,int floor,int lanes,
    float g,float mu,float e){
    #pragma omp parallel
    {
        const size_t size=1<<16;
        std::vector<char> stacks(size*n+64);
        #pragma omp for schedule(dynamic,16)
        for(int plan=0;plan<batch;plan++){
            Args a={ball,launch,tree,tri,surface,pos,hit,n,batch,ticks,leaves,count,items,source,floor,lanes,g,mu,e,plan};
            job=&a;
            Warp *w=self();
            w->n=n;
            w->done=w->current=0;
            memset(w->calls,0,sizeof w->calls);
            if(n==1){body(0);continue;}
            for(int i=0;i<n;i++){
                uintptr_t top=((uintptr_t)stacks.data()+size*(i+1))&~uintptr_t(63);
                void **s=(void**)top;
                *--s=nullptr;            // keeps the stack aligned at entry
                *--s=(void*)entrypoint;
                for(int k=0;k<6;k++)*--s=nullptr;
                w->lane[i]=s;
            }
            fiber_switch(&w->home,w->lane[0]);
        }
    }
}
