#include<bits/stdc++.h>
#include <cuda_runtime.h>
using namespace std;

#define BLOCK_SIZE 64
// #define BLOCK_SIZE 256 #TLE -> reduction overhead, decreasing blocksize decreases parallelism but lower reduction overhead.

__global__ void kernel(int *arr, int *brr, int *crr, int n){
    __shared__ int temp[BLOCK_SIZE/32];

    int idx = threadIdx.x;
    int row = blockIdx.x/n;
    int col = blockIdx.x%n;
    int warpidx = idx / 32;
    int lane = idx % 32;

    int sum = 0;
    for(int i=idx;i<n;i+=blockDim.x){
        sum += arr[n*row + i] * brr[n*i + col];
    }

    for(int off = 16; off > 0; off /= 2){
        sum += __shfl_down_sync(0xffffffff, sum, off);
    }

    if(lane == 0)
    temp[warpidx] = sum;

    __syncthreads();

    if(warpidx == 0){
        sum = (lane < blockDim.x / 32) ? temp[lane] : 0;
        for(int off = (BLOCK_SIZE/32)/2; off > 0; off /= 2){
            sum += __shfl_down_sync(0xffffffff, sum, off);
        }
        if(lane == 0){
            crr[n*row + col] = sum;
        }
    } 
}

int main(){
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    int n;
    cin>>n;
    int arr[n*n];
    int brr[n*n];
    int crr[n*n];
    for(int i=0;i<n*n;i++){
        cin>>arr[i];
    }
    for(int i=0;i<n*n;i++){
        cin>>brr[i];
    }
    int *darr, *dbrr, *dcrr;
    cudaMalloc(&darr, n*n*sizeof(int));
    cudaMalloc(&dbrr, n*n*sizeof(int));
    cudaMalloc(&dcrr, n*n*sizeof(int));
    cudaMemcpy(darr, arr, n*n*sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dbrr, brr, n*n*sizeof(int), cudaMemcpyHostToDevice);
    kernel<<<n*n, BLOCK_SIZE>>>(darr, dbrr, dcrr, n);
    cudaMemcpy(crr, dcrr, n*n*sizeof(int), cudaMemcpyDeviceToHost);
    for(int i=0;i<n*n;i++){
        cout<<crr[i]<<" ";
        if(i%n == n-1) cout<<"\n";
    }
    cudaFree(darr);
    cudaFree(dbrr);
    cudaFree(dcrr);
    return 0;
}