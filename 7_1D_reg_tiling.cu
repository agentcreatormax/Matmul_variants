#include <bits/stdc++.h>
#include <cuda_runtime.h>
using namespace std;

#define TILE 16
#define TR 4 

__global__ void kernel(int *arr, int *brr, int *crr, int n){
    __shared__ int A[TILE][TILE];
    __shared__ int B[TILE][TILE];

    int tx = threadIdx.x;
    int ty = threadIdx.y;
    int row = blockIdx.y * TILE + threadIdx.y * TR;
    int col = blockIdx.x * TILE + threadIdx.x;
    int sum[TR];
    for(int i=0;i<TR;i++){
        sum[i] = 0;
    }
    for(int i=0;i<(n+TILE-1)/TILE;i++){
        for(int k=0;k<TR;k++){
            int a_col = i * TILE + tx;
            int b_row = i * TILE + ty*TR + k;
            A[ty*TR + k][tx] = ((row+k < n) && (a_col < n)) ? arr[(row+k)*n+a_col] : 0;
            B[ty*TR + k][tx] = ((col < n) && (b_row < n)) ? brr[b_row*n+col] : 0; 
            __syncthreads();
            
        }
        for(int j=0;j<TILE;j++){
            for(int k =0;k<TR;k++)
            sum[k] += A[ty*TR + k][j] * B[j][tx];
        }
        __syncthreads();
    }
    for(int i=0;i<TR;i++){
        if(row+i < n && col < n)
        crr[(row+i)*n + col] = sum[i];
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
    dim3 blocks((n+TILE-1)/TILE, (n+TILE-1)/TILE);
    dim3 threads(TILE, TILE/TR);
    kernel<<<blocks, threads>>>(darr, dbrr, dcrr, n);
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