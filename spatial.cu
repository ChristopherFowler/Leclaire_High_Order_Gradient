//	Author: Maud El-Hachem
//	Created: July 2012
//	Modified: August 2013
//	This file contains host functions to compute spatial convolution 
//	with 2D or 3D kernels of square or cubic sizes.
//	It takes advantages of shared memory and constant memory features.
//	As shared mem and constant mem sizes are limited, the use of the spatial convolution 
//	will be limited to the following kernel sizes: <= 11x11 or <=5x5x5
//	The functions have been implemented for double precision numbers and use 3D grid.
//	Therefore, CUDA architecture version 2.0 (or higher) is needed.

#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <iostream>
#include <algorithm>
#include "spatial_h.cu"

//Align a to nearest higher multiple of b
inline int iAlignUp(int a, int b){
    return (a % b != 0) ?  (a - a % b + b) : a;
}



/////////////////////////////////////
// error checking routine
/////////////////////////////////////
extern "C" 
void checkErrors(char *label)
{
	// we need to synchronise first to catch errors due to
	// asynchroneous operations that would otherwise
	// potentially go unnoticed

	cudaError_t err;

		err = cudaDeviceSynchronize();
		if (err != cudaSuccess)
		{
			const char *e = cudaGetErrorString(err);
			fprintf(stderr, "CUDA Error: %s (at %s)\\n", e, label);
		}
	
		err = cudaGetLastError();
		if (err != cudaSuccess)
		{
			const char *e = cudaGetErrorString(err);
			fprintf(stderr, "CUDA Error: %s (at %s)\\n", e, label);
		}
}

extern "C" 
size_t devCheck()
{

	/////// BEGINNING OF DEVICE CHECK UP/////////////////
	int device_count=0; 
	int device;  // used with  cudaGetDevice() to verify cudaSetDevice() 
	int gpudevice = 0;
	size_t memsize = 0;
	// get the number of non-emulation devices  detected 
	cudaGetDeviceCount( &device_count); 
	if (gpudevice > device_count) 
	{ 
		//		printf("gpudevice >=  device_count ... exiting\n"); 
		exit(1); 
	} 
	cudaError_t cudareturn; 
	cudaDeviceProp deviceProp; 

	// get device properties
	cudaGetDeviceProperties(&deviceProp,  gpudevice); 
		//printf("[deviceProp.major.deviceProp.minor] = [%d.%d]\n", 
		//	deviceProp.major, deviceProp.minor); 
	memsize = deviceProp.totalGlobalMem;
	if (deviceProp.major > 999) 
	{ 
		//	printf("warning, CUDA Device  Emulation (CPU) detected, exiting\n"); 
		exit(1); 
	} 

	// choose a cuda device for kernel  execution 
	cudareturn=cudaSetDevice(gpudevice); 
	if (cudareturn == cudaErrorInvalidDevice) 
	{ 
		//	perror("cudaSetDevice returned  cudaErrorInvalidDevice"); 
	} 
	else 
	{ 
		// double check that device was  properly selected 
		cudaGetDevice(&device); 
		//printf("cudaGetDevice()=%d\n",device); 
	}
	return memsize;
	/////// END OF DEVICE CHECK UP/////////////////

}

//Round a / b to nearest higher integer value
inline int iDivUp(int a, int b){
    return (a % b != 0) ? (a / b + 1) : (a / b);
}
////////////////////////////////////////////////////////////////////////////////
// Prepare data for "pad to border" addressing mode
////////////////////////////////////////////////////////////////////////////////
extern "C" void padDataPeriodic2D(
								  double *d_Dst,
								  double *d_Src,
								  int outerdimx,
								  int outerdimy,
								  int Nx,
								  int Ny,
								  int pad,
								  int Neval,
								  cudaChannelFormatDesc channelDesc
								  ){
									  assert(d_Src != d_Dst);
									  dim3 threads(32, 8);
									  dim3 grid(iDivUp(outerdimx, threads.x), iDivUp(outerdimy, threads.y));
									  

									  SET_DOUBLE_BASE
									  padDataPeriodic2D_kernel<<<grid, threads>>>(
											  d_Dst,
											  d_Src,
											  outerdimx,
											  outerdimy,
											  Nx,
											  Ny,
											  pad,
											  Neval
											  );


}

extern "C" void unPadDataPeriodic2D(
									double *d_Dst,
									double *d_Src,
									int outerdimx,
									int outerdimy,
									int Nx,
									int Ny,
									int pad,
									int Neval,
									cudaChannelFormatDesc channelDesc
									)
{
	assert(d_Src != d_Dst);
	dim3 threads(32, 8);
	dim3 grid(iDivUp(outerdimx, threads.x), iDivUp(outerdimy, threads.y));

	SET_DOUBLE_BASE
	unPadDataPeriodic2D_kernel<<<grid, threads>>>(
			d_Dst,
			d_Src,
			outerdimx,
			outerdimy,
			Nx,
			Ny,
			pad,
			Neval
			);
}

////////////////////////////////////////////////////////////////////////////////
// Prepare data for "pad to border" addressing mode
////////////////////////////////////////////////////////////////////////////////
extern "C" void padDataPeriodic3D(
								  double *d_Dst,
								  double *d_Src,
								  int outerdimx,
								  int outerdimy,
								  int outerdimz,
								  int Nx,
								  int Ny,
								  int Nz,
								  int pad,
								  int Neval,
								  cudaChannelFormatDesc channelDesc
								  ){
									  assert(d_Src != d_Dst);
									  dim3 threads(16,4,4);
									  dim3 grid(iDivUp(outerdimx, threads.x), iDivUp(outerdimy, threads.y), iDivUp(outerdimz, threads.z));

									  SET_DOUBLE_BASE;

									  padDataPeriodic3D_kernel<<<grid, threads>>>(
										  d_Dst,
										  d_Src,
										  outerdimx,
										  outerdimy,
										  outerdimz,
										  Nx,
										  Ny,
										  Nz,
										  pad,
										  Neval
										  );

}

extern "C" void unPadDataPeriodic3D(
									double *d_Dst,
									double *d_Src,
									int outerdimx,
									int outerdimy,
									int outerdimz,
									int Nx,
									int Ny,
									int Nz,
									int pad,
									int Neval,
									cudaChannelFormatDesc channelDesc
									){
										assert(d_Src != d_Dst);
										dim3 threads(16,4,4);
										dim3 grid(iDivUp(outerdimx, threads.x), iDivUp(outerdimy, threads.y), iDivUp(outerdimz, threads.z));

										SET_DOUBLE_BASE;

										unPadDataPeriodic3D_kernel<<<grid, threads>>>(
											d_Dst,
											d_Src,
											outerdimx,
											outerdimy,
											outerdimz,
											Nx,
											Ny,
											Nz,
											pad,
											Neval
											);

}
extern "C" void testSpatial (int Nx, int Ny, int Nz, int Neval, int Ntime, int Npad, double *coeffX, double *coeffY, double *coeffZ)
{
	size_t memsz = devCheck();
	int is3D = 0;
	if (Nz > 1)
		is3D = 1;
	else
		is3D = 0;
			
	int		stencilSz = (Npad * 2 + 1) * (Npad * 2 + 1);

	int         outerDimx  = iAlignUp(Nx + 2 * Npad,16);
	int         outerDimy  = iAlignUp(Ny + 2 * Npad,32);
	int         outerDimz  = iAlignUp(Nz + 2 * Npad,16);
	size_t      outerVolumeSize = outerDimx * outerDimy;
	const size_t      volumeSize = Nx * Ny * Nz;
	size_t sm_sz;

	if (is3D)
	{
		outerDimy  = iAlignUp(Ny + 2 * Npad,16);
		outerVolumeSize = outerDimx * outerDimy * outerDimz;
		stencilSz *= (Npad * 2 + 1);
	}
	
	double
		*data,
		*dataOUT,
		*d_Data,
		*d_DataOUT,
		*d_PaddedData,
		*d_PaddedDataConv;

	//cudaError errnum = cudaSuccess;

	data = (double *)malloc( volumeSize * Neval * sizeof(double));
	dataOUT = (double *)malloc( volumeSize * (2+is3D) * Neval * sizeof(double));



	// CUDA events for time calculation
	cudaEvent_t start, stop;
	// initialize events
	cudaEventCreate(&start);
	cudaEventCreate(&stop);

	FILE * pFile;

	pFile = fopen ("images.txt","r");
	if (pFile!=NULL)
	{

		int nb = 0;
		int vol = Nx * Ny * Nz;
		while (!feof(pFile) && nb < vol)
		{
			for (int i = 0; i < Neval; i++)
				fscanf(pFile, "%le", &data[i * volumeSize + nb]);
			nb++;

		}
		fclose (pFile);
	}
	else
		printf("can't open images.txt\n");




	cudaMalloc((void **)&d_Data, volumeSize * Neval * sizeof(double)); 
	cudaMalloc((void **)&d_DataOUT,  volumeSize * (2+is3D) * Neval * sizeof(double));
	cudaMemcpy(d_Data, data,  volumeSize * Neval * sizeof(double), cudaMemcpyHostToDevice);
	cudaMalloc((void **)&d_PaddedData, outerVolumeSize * Neval * sizeof(double));
	cudaMalloc((void **)&d_PaddedDataConv, outerVolumeSize * (2+is3D) * Neval * sizeof(double));
	

	cudaMemset(d_DataOUT, 0,  volumeSize* (2+is3D) * Neval * sizeof(double));
	cudaMemset(d_PaddedData, 0,  outerVolumeSize * Neval * sizeof(double));
	cudaMemset(d_PaddedDataConv, 0,  outerVolumeSize * (2+is3D) * Neval * sizeof(double));


	// 32 32 for double
	cudaChannelFormatDesc channelDesc = cudaCreateChannelDesc(32, 32, 0, 0, cudaChannelFormatKindSigned);
	//printf("Nx: %d Ny: %d outerdimx: %d outerdimy: %d\n", Nx, Ny, outerDimx, outerDimy);

	// Wait for the kernel to complete
	// TO DO SYNCHRONIZE
	if(!is3D)
	{
		dim3              dimBlock;
		dim3              dimGrid;
		dimBlock.x = 16;
		dimBlock.y = 16;
		dimGrid.x  = iDivUp(outerDimx , dimBlock.x);
		dimGrid.y  = iDivUp(outerDimy , dimBlock.y);
		cudaMemcpyToSymbol(stencilX, (void *)coeffX, stencilSz * sizeof(double));
		cudaMemcpyToSymbol(stencilY, (void *)coeffY, stencilSz * sizeof(double));
		sm_sz = iAlignUp((16+Npad*2)*(16+Npad*2),32)*sizeof(double);
		cudaEventRecord(start, 0);
		for (int t = 0; t < Ntime; t++)
		{
				padDataPeriodic2D(
					d_PaddedData,
					d_Data,
					outerDimx,
					outerDimy,
					Nx,
					Ny,
					Npad,
					Neval,
					channelDesc
					);
				
				FiniteDifferencesKernel2D<<<dimGrid, dimBlock, sm_sz>>>(d_PaddedDataConv, d_PaddedData, Nx+Npad, Ny+Npad, outerDimx, outerDimy, Npad, Neval);
				unPadDataPeriodic2D(d_DataOUT,d_PaddedDataConv,outerDimx,outerDimy,Nx,Ny,Npad,Neval,channelDesc);
		}	
			UNSET_DOUBLE_BASE();
	}
	else
	{
		dim3 dimBlock3D;	
		dimBlock3D.x=16;
		dimBlock3D.y=4;
		dimBlock3D.z=4;
		

		dim3 dimGrid3D(iDivUp(outerDimx, dimBlock3D.x), iDivUp(outerDimy, dimBlock3D.y), iDivUp(outerDimz, dimBlock3D.z));
		sm_sz = iAlignUp((dimBlock3D.x+Npad*2)*(dimBlock3D.y+Npad*2)*(dimBlock3D.z+Npad*2),32)*sizeof(double);
		cudaMemcpyToSymbol(stencilX, (void *)coeffX, stencilSz * sizeof(double));
		cudaMemcpyToSymbol(stencilY, (void *)coeffY, stencilSz * sizeof(double));
		cudaMemcpyToSymbol(stencilZ, (void *)coeffZ, stencilSz * sizeof(double));			

		cudaEventRecord(start, 0);
		for (int t = 0; t < Ntime; t++)
		{
			padDataPeriodic3D(
				d_PaddedData,
				d_Data,
				outerDimx,
				outerDimy,
				outerDimz,
				Nx,
				Ny,
				Nz,
				Npad,
				Neval,
				channelDesc
				);

			FiniteDifferencesKernel3D<<<dimGrid3D, dimBlock3D, sm_sz>>>(d_PaddedDataConv, d_PaddedData, Nx+Npad, Ny+Npad, Nz+Npad, outerDimx, outerDimy, outerDimz, Npad, Neval);

			unPadDataPeriodic3D(d_DataOUT,d_PaddedDataConv,outerDimx,outerDimy,outerDimz,Nx,Ny,Nz,Npad,Neval,channelDesc);
		}	
			UNSET_DOUBLE_BASE();
	}
	
	cudaEventRecord(stop, 0);
	cudaEventSynchronize(stop);
	float totalTime;
	cudaEventElapsedTime(&totalTime, start, stop);

	cudaMemcpy(dataOUT, d_DataOUT, Nx*Ny*Nz * sizeof(double) * (2+is3D)*Neval, cudaMemcpyDeviceToHost);

	
	//printf("Total time: %.1f\n", totalTime);


	pFile = fopen ("gradX.txt","w");
	if (pFile!=NULL)
	{

		for (int j = 0; j < Nx*Ny*Nz; j++)
		{
			for (int i = 0; i < Neval; i++)
			{
				fprintf(pFile, " %2.16e", dataOUT[i* Nx*Ny*Nz + j]);
			}
			fprintf(pFile, " \n ");
		}
		fclose(pFile);
	}
	else
		printf("can't open gradX.tx\n");

	pFile = fopen ("gradY.txt","w");
	if (pFile!=NULL)
	{

		for (int j = 0; j < Nx*Ny*Nz; j++)
		{
			for (int i = Neval; i < Neval*2; i++)
			{
				fprintf(pFile, " %2.16e",  dataOUT[i* Nx*Ny*Nz + j]);
			}
			fprintf(pFile, " \n ");
		}
		fclose(pFile);
	}
	else
		printf("can't open gradY.txt\n");

	if (is3D)
	{
		pFile = fopen ("gradZ.txt","w");
		if (pFile!=NULL)
		{

			for (int j = 0; j < Nx*Ny*Nz; j++)
			{
				for (int i = Neval*2; i < Neval*3; i++)
				{
					fprintf(pFile, " %2.16e", dataOUT[i* Nx*Ny*Nz + j]);
				}
				fprintf(pFile, " \n ");
			}
			fclose(pFile);
		}
		else
			printf("can't open gradZ.tx\n");
	}

	pFile = fopen ("timecuda.txt","w");
	if (pFile!=NULL)
	{
		fprintf(pFile, " %2.8e", totalTime);
		fclose(pFile);
	}
	else
		printf("can't open timecuda.txt\n");

	cudaFree(d_DataOUT);
	cudaFree(d_Data);
	cudaFree(d_PaddedData);
	cudaFree(d_PaddedDataConv);
	free(dataOUT);
	free(data);



}
