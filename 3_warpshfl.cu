#include <bits/stdc++.h>
#include <cuda_runtime.h>
using namespace std;

__global__ void kernel(int *arr, int *brr, int *crr, int n){
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    int warpidx = idx/32;
    int warplane = idx%32;
    if(warpidx >= n*n) return;
    int sum = 0;
    int row = warpidx / n;
    int col = warpidx % n;
    for(int i=warplane;i<n;i+=32){
        sum += arr[n*row + i] * brr[n*i + col];
    }
    for(int off = 16; off > 0; off/=2){
        sum += __shfl_down_sync(0xffffffff, sum, off);
    }
    if(warplane == 0){
        crr[n*row + col] = sum;
    }
}

int main(){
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
    cudaMalloc(&darr, sizeof(arr));
    cudaMalloc(&dbrr, sizeof(brr));
    cudaMalloc(&dcrr, sizeof(crr));
    cudaMemcpy(darr, arr, sizeof(arr), cudaMemcpyHostToDevice);
    cudaMemcpy(dbrr, brr, sizeof(brr), cudaMemcpyHostToDevice);
    int threads = 256;
    int warps_in_block = 8;
    int blocks = (n*n+warps_in_block-1)/warps_in_block;
    kernel<<<blocks, threads>>>(darr, dbrr, dcrr, n);
    cudaMemcpy(crr, dcrr, sizeof(crr), cudaMemcpyDeviceToHost);
    for(int i=0;i<n*n;i++){
        cout<<crr[i]<<" ";
        if(i%n == n-1)cout<<endl;
    }
    cudaFree(darr);
    cudaFree(dbrr);
    cudaFree(dcrr);
}