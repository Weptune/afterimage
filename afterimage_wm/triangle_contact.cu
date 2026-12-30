// One lane per sphere, eight lanes per future. All times in seconds.
// The BVH is only a broad phase. Two-sided faces, edge cylinders and vertex
// spheres give continuous contact times on each linear subsegment.
struct V {float x,y,z;};
__device__ V operator+(V a,V b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
__device__ V operator-(V a,V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
__device__ V operator*(V a,float k){return {a.x*k,a.y*k,a.z*k};}
__device__ float dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
__device__ V load(const float *p){return {p[0],p[1],p[2]};}
__device__ void save(float *p,V a){p[0]=a.x;p[1]=a.y;p[2]=a.z;}
__device__ float lane(float x,int j){return __shfl_sync(0xffffffff,x,j,8);}
__device__ V lane(V x,int j){return {lane(x.x,j),lane(x.y,j),lane(x.z,j)};}
struct Hit { float t,depth; V n; };
__device__ void offer(Hit &h,float t,float depth,V n,V v){
    if(t<0.f || t>h.t || (t==h.t && depth<=h.depth))return;
    if(dot(n,v)>=-1.e-6f && depth<1.e-5f)return;
    h={t,depth,n};
}
// First entering root for a radius-r feature. u and v live in either
// the full space (vertex) or the plane perpendicular to the edge.
__device__ float entry(V u,V v,float r){
    float c=dot(u,u)-r*r, b=dot(u,v), a=dot(v,v);
    if(c<=0)return 0.f;
    float d=b*b-a*c;
    if(b>=0 || d<0 || a<1.e-16f)return 1.e20f;
    return c/(-b+sqrtf(d));
}
__device__ void rim(Hit &h,V p,V v,float r,V a,V b){
    V e=b-a,u=p-a;
    float inv=1.f/fmaxf(dot(e,e),1.e-20f),s=dot(u,e)*inv,w=dot(v,e)*inv;
    V q=u-e*s,d=v-e*w;
    float t=entry(q,d,r);
    if(t<=h.t && s+w*t>=0 && s+w*t<=1){
        V delta=q+d*t;
        float len=sqrtf(dot(delta,delta));
        if(len>1.e-7f)offer(h,t,t==0?r-len:0,delta*(1.f/len),v);
    }
    t=entry(u,v,r);
    if(t<=h.t){
        V delta=u+v*t;
        float len=sqrtf(dot(delta,delta));
        if(len>1.e-7f)offer(h,t,t==0?r-len:0,delta*(1.f/len),v);
    }
}
__device__ void triangle(Hit &h,V p,V v,float r,const float *tri){
    V a=load(tri),b=load(tri+3),c=load(tri+6),n=load(tri+9);
    float height=dot(p-a,n);
    V axis=height<0?n*(-1.f):n;
    float gap=fabsf(height)-r, speed=-dot(axis,v);
    if(gap>0 && gap>speed*h.t)return;
    float t=gap>0?gap/speed:0.f;
    V q=p+v*t;
    if(dot(cross(b-a,q-a),n)>=-1.e-7f && dot(cross(c-b,q-b),n)>=-1.e-7f &&
       dot(cross(a-c,q-c),n)>=-1.e-7f){
        offer(h,t,fmaxf(-gap,0.f),axis,v);
        return;
    }
    rim(h,p,v,r,a,b);rim(h,p,v,r,b,c);rim(h,p,v,r,c,a);
}
template<bool tight=false>
__device__ Hit sweep(V p,V v,float r,float duration,const float *tree,const float *tri,int leaves,int count){
    Hit h={duration,-1.f,{0,0,0}};
    V q=p+v*duration;
    r+=1.e-6f;
    V lo={fminf(p.x,q.x)-r,fminf(p.y,q.y)-r,fminf(p.z,q.z)-r};
    V hi={fmaxf(p.x,q.x)+r,fmaxf(p.y,q.y)+r,fmaxf(p.z,q.z)+r};
    // Heap-indexed complete binary tree with no local traversal stack.
    int k=1;
    do{
        const float *b=tree+6*k;
        bool overlaps=b[0]<=hi.x && b[1]<=hi.y && b[2]<=hi.z && b[3]>=lo.x && b[4]>=lo.y && b[5]>=lo.z;
        if(tight && overlaps){
            // Lower bound on segment-to-box distance. Reject corners of
            // the swept AABB, especially under spheres resting on fine terrain.
            V end=p+v*h.t;
            V d={fmaxf(0,fmaxf(b[0]-fmaxf(p.x,end.x),fminf(p.x,end.x)-b[3])),
                 fmaxf(0,fmaxf(b[1]-fmaxf(p.y,end.y),fminf(p.y,end.y)-b[4])),
                 fmaxf(0,fmaxf(b[2]-fmaxf(p.z,end.z),fminf(p.z,end.z)-b[5]))};
            overlaps=dot(d,d)<=r*r+1.e-6f;
        }
        if(overlaps){
            if(k<leaves){k*=2;continue;}
            int first=(k-leaves)*4;
            for(int j=first;j<first+4 && j<count;j++)triangle(h,p,v,r,tri+12*j);
        }
        k=(k+1)>>(__ffs(~k)-1);
    }while(k>1);
    return h;
}
template<bool tight=false>
__device__ bool advance(V &p,V &v,V &spin,float r,float mu,float bounce,float ratio,
                         float dt,const float *tree,const float *tri,int leaves,int count){
    float left=dt;
    for(int j=0;j<4 && left>1.e-8f;j++){
        Hit h=sweep<tight>(p,v,r,left,tree,tri,leaves,count);
        p=p+v*h.t;
        if(h.depth<0.f)return j!=0;
        left-=h.t;
        p=p+h.n*(h.depth+2.e-6f);
        float vn=dot(v,h.n);
        if(vn>=0)continue;
        float kick=-(1.f+(vn<-.1f?bounce:0.f))*vn;
        V slip=v-h.n*vn-cross(spin,h.n)*r;
        float f=fminf(1.f/(1.f+ratio),mu*kick*rsqrtf(dot(slip,slip)+1.e-20f));
        V drag=slip*f;
        v=v+h.n*kick-drag;
        spin=spin+cross(h.n,drag)*(ratio/r);
    }
    return true;
}
extern "C" __global__ void contacts(const float *body,const float *g,const float *state,
    const float *command,const float *confidence,const float *tree,const float *tri,
    const int *sizes,const float *material,float *out,float *events,int n,int batch,int ticks){
    int id=blockIdx.x*blockDim.x+threadIdx.x, plan=id/8,i=id%8;
    bool live=plan<batch && i<n;
    int idx=live?plan*n+i:0;
    const float *x=body+(live?i:0)*28,*s=state+idx*13;
    float r=x[13]*.5f, inv=x[17], ratio=r*r/(x[20]*inv),dt=1.f/120.f;
    V p=load(s),v=load(s+3),w=load(s+10);
    V gravity=load(g);
    float mu=.5f*(material[0]+x[18]),bounce=.5f*(material[1]+x[19]);
    for(int t=0;t<ticks;t++){
        if(t%18==0)v=v+load(command+((t/18)*batch*n+idx)*3)*inv;
        V start=p;
        if(live){
            v=v+gravity*dt;
            advance(p,v,w,r,mu,bounce,ratio,dt,tree,tri,sizes[0],sizes[1]);
            w=w*(1.f/(1.f+.08f*dt));
        }
        // Simultaneous Jacobi sphere impulses. Check swept relative paths
        // as well as final overlap. Every lane participates in all shuffles.
        V dv={},dw={},dp={};
        for(int j=0;j<n;j++){
            V other=lane(p,j),vel=lane(v,j),rot=lane(w,j),origin=lane(start,j);
            if(!live || i==j)continue;
            const float *b=body+j*28;
            float rad=b[13]*.5f;
            V u=origin-start,move=other-p-u;
            float time=entry(u,move,r+rad);
            if(time>1)continue;
            V d=u+move*time;
            V normal=d*rsqrtf(dot(d,d)+1.e-20f);
            V rel=vel-v;
            float vn=dot(rel,normal);
            if(vn>=-1.e-6f)continue;
            float score=confidence?confidence[idx*n+j]:1.f;
            float mass=inv+b[17];
            float impulse=-(1.f+score*.5f*(x[19]+b[19]))*vn/mass;
            V slip=rel-normal*vn-cross(w*r+rot*rad,normal);
            float tang=fminf(1.f/(mass+ratio*inv+rad*rad/b[20]),
                .5f*(x[18]+b[18])*impulse*rsqrtf(dot(slip,slip)+1.e-20f));
            V impulse3=normal*impulse-slip*tang;
            dv=dv-impulse3*inv;
            dp=dp-impulse3*(inv*(1.f-time)*dt);
            dw=dw-cross(normal,impulse3)*(r/x[20]);
            if(events && i<j){
                float *rec=events+((idx*n+j)*ticks+t)*5;
                rec[0]=impulse;rec[1]=t+time;save(rec+2,normal);
            }
        }
        p=p+dp;v=v+dv;w=w+dw;
    }
    if(live){
        float *dst=out+idx*13;
        save(dst,p);save(dst+3,v);save(dst+10,w);
        // Approximate the net rotation with the mean angular rate.
        V axis=(load(s+10)+w)*(.25f*dt*ticks);
        float theta=sqrtf(dot(axis,axis));
        V a=axis*(theta>1.e-7f?sinf(theta)/theta:1.f),b=load(s+6);
        float c=cosf(theta);
        V q=b*c+a*s[9]+cross(a,b);
        float scalar=c*s[9]-dot(a,b);
        float norm=rsqrtf(dot(q,q)+scalar*scalar+1.e-20f);
        save(dst+6,q*norm);dst[9]=scalar*norm;
    }
}
