// One thread per probe and channel. No half arithmetic or fused rounding.
// Match the FP32 PyTorch reduction order for [B,2,3,7,8,16] over dimension 4.
extern "C" __global__ void interpolate(
    const float *points, const float *origin, const int *rows,
    const unsigned short *features, float *result,
    int nx, int ny, int nz, int empty, int count, float pitch) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int channel = i & 15, p = (i >> 4) * 3;
    float frac[3];
    int base[3];
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        float c = (points[p+j] - origin[j]) / pitch - 0.5f;
        float b = floorf(c);
        base[j] = __float2int_rd(b);
        frac[j] = c - b;
    }
    float v[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        int x = base[0] + (k >> 2);
        int y = base[1] + ((k >> 1) & 1);
        int z = base[2] + (k & 1);
        int row = ((unsigned)x < nx && (unsigned)y < ny && (unsigned)z < nz)
            ? rows[(x * ny + y) * nz + z] : empty;
        unsigned short bits = features[16 * row + channel];
        float feature;
        asm("cvt.f32.f16 %0, %1;" : "=f"(feature) : "h"(bits));
        float wx = (k & 4) ? frac[0] : 1.f - frac[0];
        float wy = (k & 2) ? frac[1] : 1.f - frac[1];
        float wz = (k & 1) ? frac[2] : 1.f - frac[2];
        v[k] = (wx * wy * wz) * feature;
    }
    result[i] = (v[0]+v[4]) + (v[1]+v[5]) + (v[2]+v[6]) + (v[3]+v[7]);
}

