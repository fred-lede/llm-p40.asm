// Calibrate the matrix shape dispatch, K=2048. For each (M,B), compare 64x24
// outputs and print M B matches split_K strip_or_tf32_mode sum_order.
// Mode=32 (BF16): alternating strips with two accumulators. TF32 mode=1:
// add 4096 then truncate. Order 0: left to right. Expected matches: 1536.
// Build: nvcc -arch=sm_86 -O3 tests/gsq_splits.cu -lcublas -o build/splits
// Run on a leased SM86 (82 SM), cuBLAS 12.8, without model data.
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cassert>
#include <cstdio>
#include <vector>
#include <random>
#include <algorithm>
constexpr int K=2048;
__device__ unsigned tf(float x, int how){
    unsigned u=__float_as_uint(x);
    return (u+(how==1?4096:how==2?4095+((u>>13)&1):0))&~8191u;
}
template<bool F>
__global__ void split(void *src, float *out, int part,int how) {
    int g=threadIdx.x/4,t=threadIdx.x%4;
    unsigned *w=(unsigned*)src;
    float *x=(float*)src;
    int row=blockIdx.x*16+g;
    int col=8192+blockIdx.y*8+g;
    float a=0,b=0,c=0,d=0;
    int z=gridDim.z;
    for (int l=blockIdx.z*part;l<min((int)(blockIdx.z+1)*part,K);l+=F?8:16){
        int k=l;
        if (!F && how) {
            int step=abs(how), sub=l%part;
            k=(sub/step*z+blockIdx.z)*step+sub%step;
            if(how<0) k=K-step-k+k%step*2;
        }
        int i=(row*K+k)/(F?1:2)+t,j=(col*K+k)/(F?1:2)+t;
        if(F){
            asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                :"+f"(a),"+f"(b),"+f"(c),"+f"(d):"r"(tf(x[i],how)),"r"(tf(x[i+8*K],how)),"r"(tf(x[i+4],how)),"r"(tf(x[i+8*K+4],how)),"r"(tf(x[j],how)),"r"(tf(x[j+4],how)));
        }else{
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                :"+f"(a),"+f"(b),"+f"(c),"+f"(d):"r"(w[i]),"r"(w[i+4*K]),"r"(w[i+4]),"r"(w[i+4*K+4]),"r"(w[j]),"r"(w[j+4]));
        }
    }
    int dst=(blockIdx.z*32+blockIdx.y*8+t*2)*64+row;
    out[dst]=a;out[dst+64]=b;out[dst+8]=c;out[dst+72]=d;
}
int main(){
    cublasHandle_t h;
    assert(!cublasCreate(&h));
    assert(!cublasSetMathMode(h,CUBLAS_TF32_TENSOR_OP_MATH));
    std::mt19937 r(7);
    std::normal_distribution<float> g;
    std::vector<float> a((8192+512)*K),ref(8192*512),p(2048*128);
    for(auto &v:a)v=g(r);
    std::vector<__nv_bfloat16> b(a.begin(),a.end());
    float *in,*out,*tmp;
    assert(!cudaMalloc(&in,a.size()*4));assert(!cudaMalloc(&out,ref.size()*4));assert(!cudaMalloc(&tmp,p.size()*4));
    for(int m:{64,128,256,512,2048,8192}){
        bool f=m==256;
        if(f)assert(!cudaMemcpy(in,a.data(),a.size()*4,cudaMemcpyHostToDevice));
        else assert(!cudaMemcpy(in,b.data(),b.size()*2,cudaMemcpyHostToDevice));
        for(int n=17;n<=512;++n){
            float one=1,zero=0;
            if(f)assert(!cublasSgemm(h,CUBLAS_OP_T,CUBLAS_OP_N,m,n,K,&one,in,K,in+8192*K,K,&zero,out,m));
            else assert(!cublasGemmEx(h,CUBLAS_OP_T,CUBLAS_OP_N,m,n,K,&one,in,CUDA_R_16BF,K,in+4096*K,CUDA_R_16BF,K,&zero,out,CUDA_R_32F,m,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
            assert(!cudaMemcpy(ref.data(),out,m*n*4,cudaMemcpyDeviceToHost));
            int best=-1,sp=0,sh=0,order=0;
            for(int how: {0,1,2,16,32,64,128,256,512,-16,-32,-64,-128,-256}) for(int size:{64,96,128,160,192,224,256,288,320,352,384,416,448,512,640,704,768,1024,2048}){
                if(f && how!=1 && how!=0 && how!=2)continue;
                if(!f && how && (abs(how)<16 || K%size || size%abs(how) || best==1536))continue;
                int z=(K+size-1)/size;
                if(f) split<true><<<dim3(4,4,z),32>>>(in,tmp,size,how);
                else split<false><<<dim3(4,4,z),32>>>(in,tmp,size,how);
                assert(!cudaMemcpy(p.data(),tmp,z*2048*4,cudaMemcpyDeviceToHost));
                for(int o=0;o<3;o++){
                    int hits=0;
                    for(int i=0;i<64*24;i++){
                        float v=0;
                        if(o==2){
                            float w=0;
                            for(int j=0;j<z;j+=2){v+=p[i+j*2048]; if(j+1<z)w+=p[i+(j+1)*2048];}
                            v+=w;
                        }else for(int j=0;j<z;j++)v+=p[i+(o?z-1-j:j)*2048];
                        hits+=v==ref[(i/64)*m+i%64];
                    }
                    if(hits>best){best=hits;sp=size;sh=how;order=o;}
                }
            }
            printf("%d %d %d %d %d %d\n",m,n,best,sp,sh,order);fflush(stdout);
        }
    }
}
