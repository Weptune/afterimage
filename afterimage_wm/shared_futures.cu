// Compiled with triangle_contact.cu and candidate_futures.cu. One block owns
// one future, one lane per body. A reference records both sides of the Jacobi
// solve. Reusing only the final state would apply some impulses twice.
struct Motion { V p,v,w; };
struct Flight { V start; Motion s; };
struct Sample { Flight f; Motion end; float mesh; };
struct Bound { V start; float reach; };

__device__ Bound extent(Flight f,float r){
    V d=f.s.p-f.start;
    return {f.start,r+fmaxf(fabsf(d.x),fmaxf(fabsf(d.y),fabsf(d.z)))+1.e-5f};
}
__device__ bool near_path(Bound a,Bound b){
    V u=b.start-a.start;
    float l=a.reach+b.reach;
    return fabsf(u.x)<=l && fabsf(u.y)<=l && fabsf(u.z)<=l;
}

// Inputs are the free (post-mesh) motions, in canonical body order.
__device__ bool respond(Flight a, Flight b, const float *x, const float *y, Motion &delta){
    V u=b.start-a.start,move=b.s.p-a.s.p-u;
    float r=x[0],inv=x[1],time=entry(u,move,r+y[0]);
    if(time>1.f)return false;
    V d=u+move*time,normal=d*rsqrtf(dot(d,d)+1.e-20f),rel=b.s.v-a.s.v;
    float vn=dot(rel,normal);
    if(vn>=-1.e-6f)return false;
    float mass=inv+y[1],kick=-(1.f+.5f*(x[3]+y[3]))*vn/mass;
    V slip=rel-normal*vn-cross(a.s.w*r+b.s.w*y[0],normal);
    float tang=fminf(1.f/(3.5f*mass),.5f*(x[2]+y[2])*kick*rsqrtf(dot(slip,slip)+1.e-20f));
    V impulse=normal*kick-slip*tang;
    delta.v=delta.v-impulse*inv;
    delta.p=delta.p-impulse*(inv*(1.f-time)*(1.f/120.f));
    delta.w=delta.w-cross(normal,impulse)*(2.5f*inv/r);
    return true;
}

extern "C" __global__ void __launch_bounds__(512) branch_futures(
    const float *body,const float *controls,const float *tree,const float *tri,
    V *positions,short *hits,const Sample *ref,const short *oldHits,
    const int *dirty,Sample *trace,int *first,int *fallback,
    int n,int ticks,int leaves,int count,int bank,int debug,
    float gravity,float surfaceMu,float surfaceE){
    __shared__ Flight freeStep[512];
    __shared__ Bound bounds[512],old[512];
    __shared__ int list[512],size;
    const int i=threadIdx.x,k=blockIdx.x;
    const bool live=i<n;
    const int base=(bank?k:0)*ticks*n;
    const int row=(k*n+i)*n;
    const float *x=body+(live?i:0)*340,*cmd=controls+k*12;
    const float dt=1.f/120.f;
    Motion state={load(x+4),load(x+7),load(x+10)};
    int wake=ref?dirty[k*n+(live?i:0)]:0;
    bool dense=!ref;
    int switchAt=dense?0:ticks;
    if(live)positions[k*(ticks/10+1)*n+i]=state.p;
    for(int t=0;t<ticks;t++){
        const int idx=base+t*n+i;
        if(!dense){
            if(i==0)size=0;
            __syncthreads();
            if(live && wake<=t)list[atomicAdd(&size,1)]=i;
            __syncthreads();
            // Uniform fallback. All lanes have the previous tick's true state.
            if(4*size>=n){
                dense=true;
                switchAt=t;
                if(wake>t)wake=t;
            }
        }
        Flight f;
        float mesh=0;
        if(live){
            if(wake<=t){
                f.start=state.p;
                if(i==0){
                    for(int h=0;h<3;h++)
                        if(cmd[4*h]==t)state.v=state.v+load(cmd+4*h+1)*x[1];
                }
                if(x[13])apply_field(x,state.p,state.v,state.w,dt);
                state.v.y-=gravity*dt*.75f;
                mesh=advance<true>(state.p,state.v,state.w,x[0],.5f*(surfaceMu+x[2]),
                                   .5f*(surfaceE+x[3]),2.5f,dt,tree,tri,leaves,count);
                state.v.y-=gravity*dt*.25f;
                state.w=state.w*(1.f/(1.f+.08f*dt));
                f.s=state;
                if(!dense)old[i]=extent(ref[idx].f,x[0]);
            }else{
                f=ref[idx].f;
                mesh=ref[idx].mesh;
            }
            freeStep[i]=f;
            bounds[i]=extent(f,x[0]);
        }
        __syncthreads();
        if(live){
            Bound mine=bounds[i];
            if(wake>t){
                // A lost reference contact also changes the other participant.
                // Newly woken bodies retain their original flight this tick.
                for(int h=0;h<size;h++){
                    int j=list[h];
                    if(near_path(mine,bounds[j]) || near_path(mine,old[j])){
                        wake=t;
                        break;
                    }
                }
            }
            if(wake<=t){
                Motion delta={};
                for(int j=0;j<n;j++){
                    if(j==i || (!debug && !near_path(mine,bounds[j])))continue;
                    if(respond(f,freeStep[j],x,body+340*j,delta) && i<j){
                        if(!hits[row+j])hits[row+j]=t+1;
                    }
                }
                state={f.s.p+delta.p,f.s.v+delta.v,f.s.w+delta.w};
            }else state=ref[idx].end;
            if(trace)trace[(k*ticks+t)*n+i]={f,state,mesh};
            if((t+1)%10==0)positions[(k*(ticks/10+1)+(t+1)/10)*n+i]=state.p;
        }
        __syncthreads();
    }
    if(live)first[k*n+i]=wake;
    if(i==0)fallback[k]=switchAt;
    __syncthreads();
    if(ref && live){
        // The lower-index lane owns this row. Before it woke, every hit
        // must be unchanged. The other lane can wake on the hit tick due to
        // a third body, with no change to its flight until the next tick.
        for(int j=i+1;j<n;j++){
            int h=oldHits[((bank?k:0)*n+i)*n+j];
            if(h && h<=wake)hits[row+j]=h;
        }
    }
}

// Avoid transferring the mostly empty N*N matrix to the host. If a row
// exceeds capacity the caller reruns just this compaction with a larger buffer.
extern "C" __global__ void pack_events(const short *hits,int *out,int n,int capacity){
    int k=blockIdx.x;
    int *dst=out+k*(1+3*capacity);
    for(int p=threadIdx.x;p<n*n;p+=blockDim.x){
        int h=hits[k*n*n+p];
        if(!h)continue;
        int index=atomicAdd(dst,1);
        if(index<capacity){
            dst[1+3*index]=h;
            dst[2+3*index]=p/n;
            dst[3+3*index]=p%n;
        }
    }
}
