// Cheap planar screen, independent of the network. Fixed 120 Hz, 1.2 s.
// Approximate rolling slip and repeated impacts. It cannot verify a plan.
extern "C" __global__ void screen(const float *b, const float *u, float *result,
                                  int n, int count, float ground_friction) {
    int k = blockIdx.x*blockDim.x + threadIdx.x;
    if(k>=count) return;
    float x[8],z[8],vx[8],vz[8],sx[8],sz[8],rad[8],inv[8],mu[8],bounce[8];
    const float dt = 1.f / 120.f;
    for(int i=0;i<n;i++){
        const float *r = b+28*i;
        x[i]=r[0]; z[i]=r[2]; vx[i]=r[3]; vz[i]=r[5];
        rad[i]=r[13]*.5f; inv[i]=r[17]; mu[i]=r[18]; bounce[i]=r[19];
        sx[i]=rad[i]*r[12]; sz[i]=-rad[i]*r[10];
    }
    for(int t=0;t<144;t++){
        if(t%18==0){
            int a=(k*8+t/18)*3;
            vx[0]+=u[a]*inv[0]; vz[0]+=u[a+2]*inv[0];
        }
        for(int i=0;i<n;i++){
            if(t>=7){
                float dx=vx[i]+sx[i],dz=vz[i]+sz[i];
                float ratio=fminf(1.f/3.5f, .5f*(mu[i]+ground_friction)*9.81f*dt*
                                     rsqrtf(dx*dx+dz*dz+1.e-14f));
                vx[i]-=ratio*dx; vz[i]-=ratio*dz;
                sx[i]=(sx[i]-2.5f*ratio*dx)/(1.f+.08f*dt);
                sz[i]=(sz[i]-2.5f*ratio*dz)/(1.f+.08f*dt);
            }
            x[i]+=vx[i]*dt; z[i]+=vz[i]*dt;
        }
        for(int i=0;i<n;i++)for(int j=i+1;j<n;j++){
            float dx=x[j]-x[i], dz=z[j]-z[i], r=rad[i]+rad[j];
            float d2=dx*dx+dz*dz;
            if(d2>r*r || d2<1.e-14f)continue;
            float scale=rsqrtf(d2);
            dx*=scale; dz*=scale;
            float rx=vx[j]-vx[i], rz=vz[j]-vz[i], dot=dx*rx+dz*rz;
            if(dot>=0) continue;
            float m=inv[i]+inv[j];
            float jn=-(1.f+.5f*(bounce[i]+bounce[j]))*dot/m;
            float bound=.5f*(mu[i]+mu[j])*jn;
            float jt=fmaxf(-bound,fminf(bound,(dz*rx-dx*rz)/(3.5f*m)));
            float jx=dx*jn-dz*jt,jz=dz*jn+dx*jt;
            vx[i]-=jx*inv[i]; vz[i]-=jz*inv[i];
            vx[j]+=jx*inv[j]; vz[j]+=jz*inv[j];
        }
    }
    for(int i=0;i<n;i++){
        int p=(k*n+i)*3;
        result[p]=x[i]; result[p+1]=b[i*28+1]; result[p+2]=z[i];
    }
}

