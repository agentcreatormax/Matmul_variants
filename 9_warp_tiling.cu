#include <bits/stdc++.h>
#include <cuda_runtime.h>
using namespace std;

// no performance change wrt 2D reg tiling

#define TILE 32 // increased tile size from 16 to 32, so no.of threads launched by a block will be multiple of 32
#define TR 4 
#define TC 4
// 32 x 32 tile -> 8 x 8 threading tile - 64 threads = 2 warps in a block
// therefore, a 4 x 8 tile is considered for a warp 
#define WR 16
#define WC 32

__global__ void kernel(int *arr, int *brr, int *crr, int n){
    __shared__ int A[TILE][TILE];
    __shared__ int B[TILE][TILE];

    int tid = threadIdx.x;
    int warpid = tid / 32;
    int laneid = tid % 32;

    int warprow = warpid / (TILE/WC);
    int warpcol = warpid % (TILE/WC);

    int lanerow = laneid / (WC/TC);
    int lanecol = laneid % (WC/TC);

    int ty = warprow * (WR/TC) + lanerow;
    int tx = warpcol * (WC/TC) + lanecol;

    int row = blockIdx.y * TILE + ty * TR;
    int col = blockIdx.x * TILE + tx * TC;

    int sum[TR][TC];
    for(int i=0;i<TR;i++){
        for(int j=0;j<TC;j++)
            sum[i][j] = 0;
    }
    
    for(int i=0;i<(n+TILE-1)/TILE;i++){
        for(int k=tid; k<TILE*TILE; k+=blockDim.x){
            int r = k/TILE;
            int c = k%TILE;
            int a_row = blockIdx.y*TILE + r;
            int a_col = i * TILE + c;
            int b_row = i * TILE + r;
            int b_col = blockIdx.x*TILE + c;
            A[r][c] = ((a_row < n) && (a_col < n)) ? arr[a_row*n+a_col] : 0;
            B[r][c] = ((b_col < n) && (b_row < n)) ? brr[b_row*n+b_col] : 0; 
        }
        __syncthreads();
        for(int j=0;j<TILE;j++){
            int regA[TR];
            int regB[TC];
            for(int k1=0; k1<TR; k1++){
                regA[k1] = A[ty*TR + k1][j];
            }
            for(int k2=0; k2<TC; k2++){
                regB[k2] = B[j][tx*TC + k2];
            }
            for(int k1 = 0; k1 < TR; k1++){
                for(int k2 = 0; k2 < TC; k2++){
                    sum[k1][k2] += regA[k1]*regB[k2];
                }
            }
        }
        __syncthreads();
    }

    for(int i=0;i<TR;i++){
        for(int j=0;j<TC;j++){
            if(row+i < n && col+j < n)
            crr[(row+i)*n + (col+j)] = sum[i][j];
        }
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
    dim3 threads((TILE/TC) * (TILE/TR));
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