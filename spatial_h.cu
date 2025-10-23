//	Author: Maud El-Hachem
//	Created: July 2012
//	Modified: August 2013
//	This file contains device functions to compute spatial convolution 
//	with 2D or 3D kernels of square or cubic sizes.
//	It takes advantages of shared memory and constant memory features.
//	As shared mem and constant mem sizes are limited, the use of the spatial convolution 
//	will be limited to the following kernel sizes: <= 11x11 or <=5x5x5
//	The functions have been implemented for double precision numbers and use 3D grid.
//	Therefore, CUDA architecture version 2.0 (or higher) is needed.

#define  USE_TEXTURE 0

#if(USE_TEXTURE)
texture<int2,1,cudaReadModeElementType> texDouble;
#define\t LOAD_DOUBLE(i) fetch_double(texDouble, i)
#define  SET_DOUBLE_BASE cudaBindTexture(0, texDouble, d_Src, channelDesc)
#define  UNSET_DOUBLE_BASE() cudaUnbindTexture(texDouble)
#else
#define  LOAD_DOUBLE(i) d_Src[i]
#define  SET_DOUBLE_BASE
#define  UNSET_DOUBLE_BASE() ((void)0)
#endif


#if(USE_TEXTURE)
inline __device__ double fetch_double(texture<int2, 1> t, int i)
{
	int2 v = tex1Dfetch(t,i);
	return __hiloint2double(v.y, v.x);
}
#endif


__constant__ double stencilX[352];
__constant__ double stencilY[352];
__constant__ double stencilZ[352];


////////////////////////////////////////////////////////////////////////////////
// Prepare data for "pad to border" addressing mode
////////////////////////////////////////////////////////////////////////////////
__global__ void padDataPeriodic2D_kernel(
	double *d_Dst,
	double *d_Src,
	int outerDimx,
	int outerDimy,
	int Nx,
	int Ny,
	int pad,
	int Neval
	){
	

		const int y = blockDim.y * blockIdx.y + threadIdx.y;
		const int x = blockDim.x * blockIdx.x + threadIdx.x;
		const int borderH = Ny + pad;
		const int borderW = Nx + pad;
		const int volumePAD = outerDimx*outerDimy;
		const int volumeIN = Nx*Ny;
		const int endH = Ny + 2 * pad;
		const int endW = Nx + 2 * pad;
		int dy, dx;
		if(y < endH && x < endW){
			if(y < pad) dy = Ny - (pad - y);
			if(x < pad) dx = Nx - (pad - x);
			if(y < borderH && y >= pad) dy = y - pad;
			if(x < borderW && x >= pad) dx = x - pad;
			if(y >= borderH) dy = y - borderH;
			if(x >= borderW) dx = x - borderW;	
			for (int i = 0; i < Neval; i++)
				d_Dst[y * outerDimx + x + i*volumePAD] = LOAD_DOUBLE(dy * Nx + dx + i*volumeIN);
		}

}
////////////////////////////////////////////////////////////////////////////////
// Prepare data for "pad to border" addressing mode
////////////////////////////////////////////////////////////////////////////////
__global__ void unPadDataPeriodic2D_kernel(
	double *d_Dst,
	double *d_Src,
	int outerDimx,
	int outerDimy,
	int Nx,
	int Ny,
	int pad,
	int Neval
	){
		const int y = blockDim.y * blockIdx.y + threadIdx.y;
		const int x = blockDim.x * blockIdx.x + threadIdx.x;
		const int borderH = Ny + pad;
		const int borderW = Nx + pad;
		const int volumeCONV = outerDimx*outerDimy;
		const int volumeOUT = Nx*Ny;
		int dx, dy;
		if(y < borderH && y >= pad && x < borderW && x >= pad) 
		{
			dx = x - pad;
			dy = y - pad;
			for (int i = 0; i < Neval; i++)
			{
				d_Dst[dy * Nx + dx + i * volumeOUT] = LOAD_DOUBLE(y * outerDimx + x + i * volumeCONV);
				d_Dst[dy * Nx + dx + (Neval+i) * volumeOUT] = LOAD_DOUBLE(y * outerDimx + x + (i+Neval)*volumeCONV);
			}
		}
}

__global__ void padDataPeriodic3D_kernel(
	double *d_Dst,
	double *d_Src,
	int outerDimx,
	int outerDimy,
	int outerDimz,
	int Nx,
	int Ny,
	int Nz,
	int pad,
	int Neval
	){
		const int z = blockDim.z * blockIdx.z + threadIdx.z;
		const int y = blockDim.y * blockIdx.y + threadIdx.y;
		const int x = blockDim.x * blockIdx.x + threadIdx.x;
		const int borderD = Nz + pad;
		const int borderH = Ny + pad;
		const int borderW = Nx + pad;
			const int volumePAD = outerDimx*outerDimy*outerDimz;
		const int volumeIN = Nx*Ny*Nz;
		const int endD = Nz + 2 * pad;
		const int endH = Ny + 2 * pad;
		const int endW = Nx + 2 * pad;
		int dy, dx, dz;
		if(z < endD && y < endH && x < endW ){


			if(z < pad) dz = Nz - (pad - z);
			if(y < pad) dy = Ny - (pad - y);
			if(x < pad) dx = Nx - (pad - x);
			if(z < borderD && z >= pad) dz = z - pad;
			if(y < borderH && y >= pad) dy = y - pad;
			if(x < borderW && x >= pad) dx = x - pad;
			if(z >= borderD) dz = z - borderD;
			if(y >= borderH) dy = y - borderH;
			if(x >= borderW) dx = x - borderW;
			for (int i = 0; i < Neval; i++)
				d_Dst[z * outerDimy * outerDimx + y * outerDimx + x + i * volumePAD] = LOAD_DOUBLE(dz * Ny * Nx + dy * Nx + dx + i * volumeIN);
		}
}
__global__ void unPadDataPeriodic3D_kernel(
	double *d_Dst,
	double *d_Src,
	int outerDimx,
	int outerDimy,
	int outerDimz,
	int Nx,
	int Ny,
	int Nz,
	int pad,
	int Neval
	){
		const int z = blockDim.z * blockIdx.z + threadIdx.z;
		const int y = blockDim.y * blockIdx.y + threadIdx.y;
		const int x = blockDim.x * blockIdx.x + threadIdx.x;
		const int borderD = Nz + pad;
		const int borderH = Ny + pad;
		const int borderW = Nx + pad;
		const int volumeCONV = outerDimx*outerDimy*outerDimz;
		const int volumeOUT = Nx*Ny*Nz;

		int dy, dx, dz;

		if(z < borderD && z >= pad && y < borderH && y >= pad && x < borderW && x >= pad)
		{
			dz = z - pad;
			dy = y - pad;
			dx = x - pad;
			for (int i = 0; i < Neval; i++)
			{
				d_Dst[dz * Ny * Nx + dy * Nx + dx + i * volumeOUT] = LOAD_DOUBLE(z * outerDimx * outerDimy + y * outerDimx + x + i * volumeCONV);
				d_Dst[dz * Ny * Nx + dy * Nx + dx + (i+Neval) * volumeOUT] = LOAD_DOUBLE(z * outerDimx * outerDimy + y * outerDimx + x + (i+Neval) * volumeCONV);
				d_Dst[dz * Ny * Nx + dy * Nx + dx + (i+2*Neval) * volumeOUT] = LOAD_DOUBLE(z * outerDimx * outerDimy + y * outerDimx + x + (i+2*Neval) * volumeCONV);
			}
		}
	
}

__global__ void FiniteDifferencesKernel2D(double *output,
										  const double *input,
										  const int Nx,
										  const int Ny,
										  const int dimx,
										  const int dimy,
										  const int Npad,
										  const int Neval)
{
	bool valid = true;
	const int taille = Npad*2+1;

	const int gIdx = blockIdx.x * blockDim.x + threadIdx.x;
	const int gIdy = blockIdx.y * blockDim.y + threadIdx.y;
	const int lIdx = threadIdx.x;
	const int lIdy = threadIdx.y;
	const int workx = blockDim.x;
	const int worky = blockDim.y;
	extern __shared__ double tile[];
	const int volume = dimx*dimy;
	const int smDimx = 16 + 2 * Npad;

	int outputIndex;

	const int tx = lIdx + Npad;
	const int ty = lIdy + Npad;

	// Nx and Ny parameters are equal to initial Nx, Ny added to Npad
	if (gIdx >= Nx)
		valid = false;
	if (gIdy >= Ny)
		valid = false;

	// corresponding index in data vector
	int index = gIdx + dimx*gIdy;
	// Advance outputIndex to start of inner volume
	outputIndex = index;
	outputIndex += Npad * dimx + Npad;

	if (valid)

	for (int j=0; j<Neval; j++)
	{
		// if out of boundary in shared memory scope
		// periodic conditions
		// 0|0|0
		// - - -
		// x|T|x
		// - - -
		// 0|0|0    

		if (lIdx < Npad )
		{
			tile[ty * smDimx + lIdx] = input[index + Npad * dimx];
			tile[ty * smDimx + lIdx + workx + Npad] = input[index + Npad * dimx + Npad + workx];
		}
		// 0|x|0
		// - - -
		// 0|T|0
		// - - -
		// 0|x|0
		//

		if (lIdy < Npad) 
		{
			tile[lIdy * smDimx + tx]                  = input[index + Npad];
			tile[(lIdy + worky + Npad) * smDimx + tx]	= input[index + (worky + Npad) * dimx + Npad];
		}
		// x|0|x
		// - - -
		// 0|T|0
		// - - -
		// x|0|x
		if ((lIdy < Npad) && (lIdx < Npad))
		{
			tile[lIdy * smDimx + lIdx] = input[index];
			tile[(lIdy + worky + Npad) * smDimx + lIdx + workx + Npad] = input[index + (worky + Npad) * dimx + Npad + workx];
			tile[(lIdy + worky + Npad) * smDimx + lIdx] = input[index + (worky + Npad) * dimx];
			tile[lIdy * smDimx + lIdx + workx + Npad] = input[index + workx + Npad];
		}
		
		tile[ty * smDimx + tx] =  input[outputIndex+j*volume];
		// wait for all threads to finish
		__syncthreads();

		// Compute the output value
		double valueX = 0, valueY = 0;

		// tile
		double temp = 0.0;
		int pos = 0;
		for (int x=Npad; x>=-Npad; x--){
			#pragma unroll 
			for (int y=Npad; y>=-Npad; y--){
				temp = tile[(ty-y) * smDimx + tx - x];
				pos = x + Npad + (y+Npad) * taille;
				valueX += stencilX[pos] * temp;
				valueY += stencilY[pos] * temp;
				}
		}

		__syncthreads();
		// Store the output value

		output[outputIndex + j * volume] = valueX;	
		output[outputIndex + (j + Neval) * volume] = valueY;
		index  += volume;
	}

}

__global__ void FiniteDifferencesKernel3D(double *output,
										  const double *input,
										  const int Nx,
										  const int Ny,
										  const int Nz, 
										  const int dimx,
										  const int dimy,
										  const int dimz, 
										  const int Npad,
										  const int Neval)
{
	bool valid = true;
	const int taille = Npad*2+1;

	const int gIdx = blockIdx.x * blockDim.x + threadIdx.x;
	const int gIdy = blockIdx.y * blockDim.y + threadIdx.y;
	const int gIdz = blockIdx.z * blockDim.z + threadIdx.z;
	const int lIdx = threadIdx.x;
	const int lIdy = threadIdx.y;
	const int lIdz = threadIdx.z;
	const int workx = blockDim.x;
	const int worky = blockDim.y;
	const int workz = blockDim.z;
	const int volume = dimx*dimy*dimz;
	const int smDimx = workx + 2 * Npad;
	const int smDimy = (worky+2*Npad)*smDimx;
	const int stride_z = dimx*dimy;

	extern __shared__ double tile[];

	int outputIndex = 0;

	const int tx = lIdx+Npad;
	const int ty = lIdy+Npad;
	const int tz = lIdz+Npad;

	// Nx, Ny and Nz parameters are equal to initial Nx, Ny, Nz added to Npad
	if (gIdx >= Nx)
		valid = false;
	if (gIdy >= Ny)
		valid = false;
	if (gIdz >= Nz)
		valid = false;


	// corresponding index in data vector
	int index = gIdx + dimx * gIdy + stride_z * gIdz;

	outputIndex = index;
	outputIndex += Npad * dimx + Npad * stride_z + Npad ;
	
	if (valid)
	
	for (int j = 0; j < Neval; j++)
	{
		// if out of boundary in shared memory scope
		// periodic conditions

		// 0|0|0
		// - - -
		// x|T|x
		// - - -
		// 0|0|0    
		
		// 0|x|0
		// - - -
		// 0|T|0
		// - - -
		// 0|x|0

		if (lIdx < Npad)
		{
			tile[tz * smDimy + ty * smDimx + lIdx] = input[index + Npad * stride_z + Npad * dimx];
			tile[tz * smDimy + ty * smDimx + (lIdx + workx + Npad)] = input[index + Npad * stride_z + Npad * dimx + workx + Npad];
		}
		if (lIdy < Npad)
		{
			tile[tz * smDimy + lIdy * smDimx + tx]                  = input[index + Npad * stride_z + Npad];
			tile[tz * smDimy + (lIdy + worky + Npad) * smDimx + tx]	= input[index + (worky + Npad) * dimx + Npad * stride_z + Npad];
		}
		if (lIdz < Npad)
		{
			tile[lIdz * smDimy + ty * smDimx + tx]                  = input[index + Npad + Npad * dimx];
			tile[(lIdz + workz + Npad) * smDimy + ty * smDimx + tx]	= input[index + (workz + Npad) * stride_z + Npad * dimx + Npad];
		}
		if (lIdx < Npad && lIdy < Npad)
		{
			tile[tz * smDimy + lIdy * smDimx + lIdx] = input[index + Npad * stride_z];
			tile[tz * smDimy + (lIdy + worky + Npad) * smDimx + lIdx] = input[index + Npad * stride_z + (worky + Npad) * dimx];
			tile[tz * smDimy + lIdy * smDimx + lIdx + workx + Npad] = input[index + Npad * stride_z + workx + Npad];
			tile[tz * smDimy + (lIdy + worky + Npad) * smDimx + lIdx + workx + Npad] = input[index + Npad * stride_z + (worky + Npad) * dimx + workx + Npad];
		}
		if (lIdy < Npad && lIdz < Npad)
		{
			tile[lIdz * smDimy + lIdy * smDimx + tx] = input[index + Npad];
			tile[lIdz * smDimy + (lIdy + worky + Npad) * smDimx + tx] = input[index + Npad + (worky + Npad) * dimx];
			tile[(lIdz + workz + Npad) * smDimy + lIdy * smDimx + tx] = input[index + (workz + Npad) * stride_z + Npad];
			tile[(lIdz + workz + Npad) * smDimy + (lIdy + worky + Npad) * smDimx + tx] = input[index + Npad + (worky + Npad) * dimx + (workz + Npad) * stride_z];
		}
		if (lIdz < Npad && lIdx < Npad)
		{
			tile[lIdz * smDimy + ty * smDimx + lIdx] = input[index + Npad * dimx];
			tile[(lIdz + workz + Npad) * smDimy + ty * smDimx + lIdx] = input[index + Npad * dimx + (workz + Npad) * stride_z];
			tile[lIdz * smDimy + ty * smDimx + lIdx + workx + Npad] = input[index + Npad * dimx + workx + Npad];
			tile[(lIdz + workz + Npad) * smDimy + ty * smDimx + lIdx + workx + Npad] = input[index + Npad * dimx + workx + Npad + (workz + Npad) * stride_z];
		}


		// x|0|x
		// - - -
		// 0|T|0
		// - - -
		// x|0|x
		if ((lIdy < Npad) && (lIdx < Npad) && (lIdz < Npad))
		{
			tile[lIdz * smDimy + lIdy * smDimx + lIdx] = input[index];
			tile[(lIdz + workz + Npad) * smDimy + lIdy * smDimx + lIdx] = input[index + (workz + Npad) * stride_z];
			tile[lIdz * smDimy + (lIdy + worky + Npad) * smDimx + lIdx + workx + Npad] 
			= input[index + (worky + Npad) * dimx  + workx + Npad];
			tile[(lIdz + workz + Npad) * smDimy + (lIdy + worky + Npad) * smDimx + lIdx + workx + Npad] 
			= input[index + (workz + Npad) * stride_z + (worky + Npad) * dimx + workx + Npad];
			tile[lIdz * smDimy + (lIdy + worky + Npad) * smDimx + lIdx] = input[index + (worky + Npad) * dimx];
			tile[(lIdz + workz + Npad) * smDimy + (lIdy + worky + Npad) * smDimx + lIdx] = input[index + (workz + Npad) * stride_z + (worky + Npad) * dimx];
			tile[lIdz * smDimy + lIdy * smDimx + lIdx + workx + Npad] = input[index + workx + Npad];
			tile[(lIdz + workz + Npad) * smDimy + lIdy * smDimx + lIdx + workx + Npad] = input[index + (workz + Npad) * stride_z + workx + Npad];
		}

		// Update the data slice in the local tile
		tile[tz * smDimy + ty * smDimx + tx] = input[outputIndex+j*volume];
		__syncthreads();


		// Compute the output value
		double valueX = 0, valueY = 0, valueZ = 0;

		// tile
		double temp ;
		int pos;
		for (int x=Npad; x>=-Npad; x--){
			for (int y=Npad; y>=-Npad; y--){
				#pragma unroll 
				for (int z=Npad; z>=-Npad; z--){
						temp = tile[(tz-z) * smDimy + (ty-y) * smDimx + tx - x];
						pos = x + Npad + (y+Npad) * taille +  (z+Npad) * taille * taille;
						valueX += stencilX[pos] * temp;
						valueY += stencilY[pos] * temp;
						valueZ += stencilZ[pos] * temp;
				}
			}
		}

		__syncthreads();

		// Store the output value
		output[outputIndex+j*volume] = valueX;
		output[outputIndex+(j+Neval)*volume] = valueY;
		output[outputIndex+(j+2*Neval)*volume] = valueZ;
		index += volume;
	}
}
