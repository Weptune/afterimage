// Compiled after triangle_contact.cu, which supplies the vector math, swept
// triangle tests and sphere entry time. Differences from candidate_futures.cu:
// every future sets one body's initial velocity, each triangle carries its own
// friction and bounce, the editor floor is an exact plane, and first contacts
// are recorded per scene item. This is a screen. Rapier decides what counts.
struct Touch { Hit h; int triangle; };

// The older kernels always reserve eight lanes per future. Here a future takes
// the smallest power of two that fits its balls, so one ball uses one lane.
__device__ V across(V x,int j,int lanes){
    return {__shfl_sync(0xffffffff,x.x,j,lanes),__shfl_sync(0xffffffff,x.y,j,lanes),
            __shfl_sync(0xffffffff,x.z,j,lanes)};
}

__device__ Touch nearest(V p,V v,float r,float duration,const float *tree,const float *tri,
                         int leaves,int count,int ground){
    Touch c={{duration,-1.f,{0,0,0}},-2};
    if(ground){
        // The solver floor is a slab whose top face is y=0.
        float gap=p.y-r,speed=-v.y;
        if(gap<=0.f || gap<=speed*duration){
            float before=c.h.depth;
            offer(c.h,gap>0.f?gap/speed:0.f,fmaxf(-gap,0.f),{0,1,0},v);
            if(c.h.depth!=before)c.triangle=-1;
        }
    }
    V q=p+v*duration;
    float reach=r+1.e-6f;
    V lo={fminf(p.x,q.x)-reach,fminf(p.y,q.y)-reach,fminf(p.z,q.z)-reach};
    V hi={fmaxf(p.x,q.x)+reach,fmaxf(p.y,q.y)+reach,fmaxf(p.z,q.z)+reach};
    if(!count)return c;
    int k=1;
    do{
        const float *b=tree+6*k;
        if(b[0]<=hi.x && b[1]<=hi.y && b[2]<=hi.z && b[3]>=lo.x && b[4]>=lo.y && b[5]>=lo.z){
            if(k<leaves){k*=2;continue;}
            int first=(k-leaves)*4;
            for(int j=first;j<first+4 && j<count;j++){
                float t=c.h.t,depth=c.h.depth;
                triangle(c.h,p,v,r,tri+12*j);
                if(c.h.t!=t || c.h.depth!=depth)c.triangle=j;
            }
        }
        k=(k+1)>>(__ffs(~k)-1);
    }while(k>1);
    return c;
}

// coat rows are item index, friction, bounce for each packed triangle.
__device__ void glide(V &p,V &v,V &spin,float r,float mu,float e,float dt,const float *tree,
                      const float *tri,const float *coat,int leaves,int count,int ground,
                      float groundMu,float groundE,int *hits,int tick){
    float left=dt;
    for(int j=0;j<4 && left>1.e-8f;j++){
        Touch c=nearest(p,v,r,left,tree,tri,leaves,count,ground);
        p=p+v*c.h.t;
        if(c.h.depth<0.f)return;
        left-=c.h.t;
        V n=c.h.n;
        p=p+n*(c.h.depth+2.e-6f);
        float friction=groundMu,bounce=groundE;
        if(c.triangle>=0){
            const float *s=coat+3*c.triangle;
            int item=(int)s[0];
            if(!hits[item])hits[item]=tick;
            friction=s[1];bounce=s[2];
        }
        float vn=dot(v,n);
        if(vn>=0)continue;
        float kick=-(1.f+(vn<-.1f?.5f*(bounce+e):0.f))*vn;
        V slip=v-n*vn-cross(spin,n)*r;
        float f=fminf(1.f/3.5f,.5f*(friction+mu)*kick*rsqrtf(dot(slip,slip)+1.e-20f));
        V drag=slip*f;
        v=v+n*kick-drag;
        spin=spin+cross(n,drag)*(2.5f/r);
    }
}

// Ball rows are radius, inverse mass, friction, bounce, position, velocity, spin.
// A warp holds 32/lanes futures, one lane per ball. Idle lanes still shuffle.
extern "C" __global__ void launches(const float *ball,const float *launch,const float *tree,
    const float *tri,const float *coat,float *positions,int *hits,int n,int batch,int ticks,
    int leaves,int count,int items,int source,int ground,int lanes,float gravity,float groundMu,float groundE){
    int id=blockIdx.x*blockDim.x+threadIdx.x,plan=id/lanes,i=id%lanes;
    bool live=plan<batch && i<n;
    const float *x=ball+(live?i:0)*13;
    V p=load(x+4),v=load(x+7),w=load(x+10);
    if(live && i==source)v=load(launch+3*plan);
    float r=x[0],inv=x[1];
    const float dt=1.f/120.f;
    int frames=ticks/10+1,width=items+n;
    int *row=hits+(live?plan*n+i:0)*width;
    if(live)save(positions+3*(plan*frames*n+i),p);
    for(int t=0;t<ticks;t++){
        V start=p;
        if(live){
            // Two solver iterations in the native reference.
            v.y-=gravity*dt*.75f;
            glide(p,v,w,r,x[2],x[3],dt,tree,tri,coat,leaves,count,ground,groundMu,groundE,row,t+1);
            v.y-=gravity*dt*.25f;
            w=w*(1.f/(1.f+.08f*dt));
        }
        V dv={},dw={},dp={};
        for(int j=0;j<n && n>1;j++){
            V other=across(p,j,lanes),vel=across(v,j,lanes),rot=across(w,j,lanes),origin=across(start,j,lanes);
            if(!live || i==j)continue;
            const float *b=ball+j*13;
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
            if(!row[items+j])row[items+j]=t+1;
        }
        p=p+dp;v=v+dv;w=w+dw;
        if(live && (t+1)%10==0)save(positions+3*((plan*frames+(t+1)/10)*n+i),p);
    }
}
