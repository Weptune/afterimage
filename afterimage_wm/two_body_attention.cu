// FP16 scaled dot product attention for 2 tokens, 13 heads, head width 32.
// Pack four independent heads into a warp. Each pair keeps its own softmax.
// Use tensor-core accumulation for both products, including the two-term PV.
typedef unsigned U;
__device__ inline U halves(float x, float y) {
    U bits;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(bits) : "f"(y),"f"(x));
    return bits;
}

__device__ inline void mma(float &a,float &b,float &c,float &d,
                           U x,U y,U z,U w,U u,U v) {
    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(a),"+f"(b),"+f"(c),"+f"(d)
        : "r"(x),"r"(y),"r"(z),"r"(w),"r"(u),"r"(v));
}

// Address in half2 units. Each head owns two noncontiguous body tokens.
__device__ inline int addr(int h, int token) {
    return (h/13*2 + token)*624 + h%13*16;
}

extern "C" __global__ void pair_attention(const U* q,const U* k,const U* v,U* dst) {
    int lane = threadIdx.x & 31;
    int row = lane >> 2, col = lane & 3;
    int base = (blockIdx.x * blockDim.x + threadIdx.x) / 32 * 4;
    int h = base + (row >> 1);
    int offset = addr(h, row & 1) + col;
    float a=0,b=0,c=0,d=0;
    #pragma unroll
    for(int j=0; j<16; j+=8) {
        mma(a,b,c,d, q[offset+j],0,q[offset+j+4],0,k[offset+j],k[offset+j+4]);
    }
    // Only columns for this row's head belong in its two-way normalization.
    int source = row*4 + (row>>1);
    a = __shfl_sync(0xffffffff,a,source);
    b = __shfl_sync(0xffffffff,b,source);
    // Preserve the two separate FP32 roundings in the PyTorch 2.6 backend.
    a = (a * 0.17677669529663688f) * 1.4426950408889634f;
    b = (b * 0.17677669529663688f) * 1.4426950408889634f;
    float top = fmaxf(a,b);
    float left = exp2f(a-top), right = exp2f(b-top);
    float inv = 1.f / (left+right);
    U p = col == (row>>1) ? halves(left,right) : 0;
    int result = (h/13*2 + (row&1))*208 + h%13*16 + col;
    // The first 8 rows process channels 0..15, the second 8 process 16..31.
    #pragma unroll
    for(int j=0; j<8; j+=4) {
        int i = addr(base+col,0) + row/2 + j;
        int shift = (row & 1)*16;
        U lo = ((v[i] >> shift)&65535u) | ((v[i+624] >> shift)<<16);
        U hi = ((v[i+8] >> shift)&65535u) | ((v[i+632] >> shift)<<16);
        float x=0,y=0,z=0,w=0;
        mma(x,y,z,w,p,0,0,p,lo,hi);
        dst[result+j] = halves(x*inv,y*inv);
        dst[result+j+8] = halves(z*inv,w*inv);
    }
}

