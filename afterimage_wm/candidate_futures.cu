// Compiled after triangle_contact.cu. Its BVH, swept triangle tests, and
// frictional mesh response are shared with the original multi-body solver.
// Body rows are radius, inverse mass, friction, bounce, pose (p,v,w), field flag,
// then bias[6], left[16,14], right[6,16] exported by the frozen V2 program.
__device__ void apply_field(const float *x, V p, V &v, V &w, float dt) {
    const float *bias=x+14,*left=bias+6,*right=left+224;
    V d=p-load(x+4);
    float features[14]={1,p.x/4,p.y/4,p.z/4,d.x/4,d.y/4,d.z/4,
                        v.x/6,v.y/6,v.z/6,w.x/20,w.y/20,w.z/20,sqrtf(dot(v,v))/6};
    float z[6];
    #pragma unroll
    for(int j=0;j<6;j++)z[j]=bias[j];
    if(x[13]>1.f){
        for(int k=0;k<16;k++){
            float a=0;
            #pragma unroll
            for(int j=0;j<14;j++)a+=left[k*14+j]*features[j];
            float h=tanhf(a);
            #pragma unroll
            for(int j=0;j<6;j++)z[j]+=right[j*16+k]*h;
        }
    }
    #pragma unroll
    for(int j=0;j<6;j++){
        float limit=j<3?32.f:10.f;
        z[j]=fminf(limit,fmaxf(-limit,z[j]));
    }
    v=v+load(z)*dt;
    w=w+load(z+3)*(2.5f*x[1]*dt/(x[0]*x[0]));
}

// One warp holds four independent futures. Inactive lanes must participate
// in shuffles, including in a partial last warp. Time is measured in 120 Hz ticks.
extern "C" __global__ void futures(const float *body, const float *controls,
    const float *tree,const float *tri,float *positions,int *hits,
    int n,int batch,int ticks,int leaves,int count,float gravity,float surfaceMu,float surfaceE){
    int id=blockIdx.x*blockDim.x+threadIdx.x,plan=id/8,i=id%8;
    bool live=plan<batch && i<n;
    const float *x=body+(live?i:0)*340;
    const float *cmd=controls+(live?plan:0)*12;
    V p=load(x+4),v=load(x+7),w=load(x+10);
    float r=x[0],inv=x[1],mu=.5f*(surfaceMu+x[2]),e=.5f*(surfaceE+x[3]);
    const float dt=1.f/120.f;
    int frames=ticks/10+1;
    if(live)save(positions+3*(plan*frames*n+i),p);
    int next=0;
    for(int t=0;t<ticks;t++){
        V start=p;
        if(live){
            if(i==0 && next<3 && cmd[4*next]==t){
                v=v+load(cmd+4*next+1)*inv;
                next++;
            }
            if(x[13])apply_field(x,p,v,w,dt);
            // Two solver iterations in the native reference.
            v.y-=gravity*dt*.75f;
            advance<true>(p,v,w,r,mu,e,2.5f,dt,tree,tri,leaves,count);
            v.y-=gravity*dt*.25f;
            w=w*(1.f/(1.f+.08f*dt));
        }
        V dv={},dw={},dp={};
        for(int j=0;j<n;j++){
            V other=lane(p,j),vel=lane(v,j),rot=lane(w,j),origin=lane(start,j);
            if(!live || i==j)continue;
            const float *b=body+j*340;
            V u=origin-start,move=other-p-u;
            float time=entry(u,move,r+b[0]);
            if(time>1.f)continue;
            V d=u+move*time;
            V normal=d*rsqrtf(dot(d,d)+1.e-20f),rel=vel-v;
            float vn=dot(rel,normal);
            if(vn>=-1.e-6f)continue;
            float mass=inv+b[1],kick=-(1.f+.5f*(x[3]+b[3]))*vn/mass;
            V slip=rel-normal*vn-cross(w*r+rot*b[0],normal);
            float tang=fminf(1.f/(3.5f*mass),.5f*(x[2]+b[2])*kick*rsqrtf(dot(slip,slip)+1.e-20f));
            V impulse=normal*kick-slip*tang;
            dv=dv-impulse*inv;
            dp=dp-impulse*(inv*(1.f-time)*dt);
            dw=dw-cross(normal,impulse)*(2.5f*inv/r);
            int index=(plan*n+i)*n+j;
            if(i<j && !hits[index])hits[index]=t+1;
        }
        p=p+dp;v=v+dv;w=w+dw;
        if(live && (t+1)%10==0)save(positions+3*((plan*frames+(t+1)/10)*n+i),p);
    }
}
