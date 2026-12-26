#include<bits/stdc++.h>
#include <cuda_runtime.h>
using namespace std;

#define BLOCK_SIZE 256

__global__ void kernel(int *arr, int *brr, int *crr, int n){
    __shared__ int temp[BLOCK_SIZE];
    int idx = threadIdx.x;
    int row = blockIdx.x/n;
    int col = blockIdx.x%n;

    int sum = 0;
    for(int i=idx;i<n;i+=blockDim.x){
        sum += arr[n*row + i] * brr[n*i + col];
    }
    temp[idx] = sum;

    __syncthreads();
    
    for(int stride = 256/2; stride > 0; stride /= 2){
        if(idx < stride)
        temp[idx] += temp[idx + stride];

        __syncthreads();
    }

    if(idx == 0){
        crr[n*row + col] = temp[0];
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
    cudaMalloc(&darr, n*n*sizeof(int));
    cudaMalloc(&dbrr, n*n*sizeof(int));
    cudaMalloc(&dcrr, n*n*sizeof(int));
    cudaMemcpy(darr, arr, n*n*sizeof(int), cudaMemcpyHostToDevice);
    cudaMemcpy(dbrr, brr, n*n*sizeof(int), cudaMemcpyHostToDevice);
    kernel<<<n*n, BLOCK_SIZE>>>(darr, dbrr, dcrr, n);
    cudaMemcpy(crr, dcrr, n*n*sizeof(int), cudaMemcpyDeviceToHost);
    for(int i=0;i<n*n;i++){
        cout<<crr[i]<<" ";
        if(i%n == n-1) cout<<endl;
    }
    cudaFree(darr);
    cudaFree(dbrr);
    cudaFree(dcrr);
    return 0;
}