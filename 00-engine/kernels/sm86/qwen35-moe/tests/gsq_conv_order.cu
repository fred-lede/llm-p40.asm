// Calibrate the PLE im2col reduction over K=4. Print B and mismatch counts
// for serial, adjacent pairs, even/odd pairs, reverse, and outer/inner pairs.
// The matching tree must have zero differences for all 8192 channels.
// Build: nvcc -arch=sm_86 -O3 tests/gsq_conv_order.cu -lcublas -o build/conv_order
// Run on a leased SM86 (82 SM), cuBLAS 12.8, without model data.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cassert>
#include <vector>
#include <random>
#include <algorithm>
int main(){
    cublasHandle_t h;
    assert(!cublasCreate(&h));assert(!cublasSetMathMode(h,CUBLAS_TF32_TENSOR_OP_MATH));
    std::mt19937 r(23);
    std::normal_distribution<float> g;
    std::vector<__nv_bfloat16> a(8192*4*129);
    for(auto &v:a) v=g(r);
    std::vector<float> out(128*8192);
    __nv_bfloat16 *in;
    float *y;
    assert(!cudaMalloc(&in,a.size()*2));assert(!cudaMalloc(&y,out.size()*4));
    assert(!cudaMemcpy(in,a.data(),a.size()*2,cudaMemcpyHostToDevice));
    for(int n=9;n<=128;n++){
        float one=1,zero=0;
        assert(!cublasGemmStridedBatchedEx(h,CUBLAS_OP_T,CUBLAS_OP_N,1,n,4,&one,in,CUDA_R_16BF,4,4,in+8192*4,CUDA_R_16BF,4,4*n,&zero,y,CUDA_R_32F,1,n,8192,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        assert(!cudaMemcpy(out.data(),y,8192*n*4,cudaMemcpyDeviceToHost));
        int u[6]={};
        for(int j=0;j<8192*n;j++){
            float x[4];
            for(int k=0;k<4;k++)x[k]=float(a[(j/n)*4+k])*float(a[8192*4+4*j+k]);
            float z=out[j];
            u[0]+=z!=x[0]+x[1]+x[2]+x[3];
            u[1]+=z!=(x[0]+x[1])+(x[2]+x[3]);
            u[2]+=z!=(x[0]+x[2])+(x[1]+x[3]);
            u[3]+=z!=x[3]+x[2]+x[1]+x[0];
            u[4]+=z!=(x[0]+x[3])+(x[2]+x[1]);
        }
        printf("%d %d %d %d %d %d\n",n,u[0],u[1],u[2],u[3],u[4]);
    }
}
