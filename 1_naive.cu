#include<bits/stdc++.h>
#include <cuda_runtime.h>
using namespace std;

#define BLOCK_SIZE 256

__global__ void kernel(int *arr, int *brr, int *crr, int n){
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    int row = idx / n;
    int col = idx % n;
    if(idx >= n*n) return;
    int sum = 0;
    for(int i=0;i<n;i++){
        sum += arr[row*n + i] * brr[i*n + col];
    }
    crr[idx] = sum;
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
    kernel<<<(n*n + BLOCK_SIZE - 1)/BLOCK_SIZE, BLOCK_SIZE>>>(darr, dbrr, dcrr, n);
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