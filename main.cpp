//	Author: Maud El-Hachem
//	Created: July 2012
//	Modified: August 2013

#include <stdio.h>
#include <stdlib.h>


// testSpatial function
// PARAMETERS  :	int Nx				: the size of original data in X direction
//					int Ny				: the size of original data in Y direction
//					int Nz				: the size of original data in Z direction
//					int Neval			: the number of evaluation requested for each stencil 
//										--> original data file should contain nEval data columns
//					int Ntime			: the number of times the convolution process should be repeated on original data
//					double *coeffX		: the stencil to be applied in the X direction
//					double *coeffY		: the stencil to be applied in the Y direction
//					double *coeffZ		: the stencil to be applied in the Z direction
extern "C" void testSpatial(int Nx, int Ny, int Nz, int Neval, int Ntime, int Npad,
	double *coeffX, double *coeffY, double *coeffZ);

int main(int argc, char **argv)
{
	double Nx=0, Ny=0, Nz=0, Neval=0, Ntime=0, model=0;
	double nPad=0;
	double *stencilX, *stencilY, *stencilZ;
	FILE * pFile;

	pFile = fopen ("infos.txt","r");
	if (pFile!=NULL)
	{
		// mettre le pour double
		fscanf(pFile, "%le\n", &Nx); // expect 1 successful conversion
		fscanf(pFile, "%le\n", &Ny);
		fscanf(pFile, "%le\n", &Nz);
		fscanf(pFile, "%le\n", &Neval);
		fscanf(pFile, "%le\n", &Ntime);
		fscanf(pFile, "%le\n", &model);
		fclose (pFile);
	}
	else
		printf("can't open infos.txt\n");

	clearerr (pFile);
	pFile = fopen ("kernels.txt","r");
	if (pFile!=NULL)
	{
		//fscanf(pFile, "%le\n", &nPad); // expect 1 successful conversion
		fscanf(pFile, "%le\n", &nPad); // expect 1 successful conversion
		int taille = nPad * 2 + 1;

		if (model == 2)
			taille = taille*taille;
		if (taille > 121)
		{
			printf("Hors taille\n");
			pFile = fopen ("timecuda.txt","w");
			if (pFile!=NULL)
			{
				fprintf(pFile, "0.0");
				fclose(pFile);
			}
			else
				printf("can't open timecuda.txt\n");
			return 0;
		}
		if (model == 3)
		{
			taille = taille*taille*taille;
			if (taille > 343)
			{
				printf("Hors taille\n");
				pFile = fopen ("timecuda.txt","w");
				if (pFile!=NULL)
				{
					fprintf(pFile, "0.0");
					fclose(pFile);
				}
				else
					printf("can't open timecuda.txt\n");
				return 0;
			}
		}
		stencilX = (double *)malloc(taille * sizeof(double));
		stencilY = (double *)malloc(taille * sizeof(double));

		for (int i = 0; i < taille; i++)
		{
			fscanf(pFile, "%le\n", &stencilX[i]);
		}
		for (int i = 0; i < taille; i++)
		{
			fscanf(pFile, "%le\n", &stencilY[i]);
		}
		if (model == 3)
		{
			stencilZ = (double *)malloc(taille * sizeof(double));
			for (int i = 0; i < taille; i++)
			{
				fscanf(pFile, "%le\n", &stencilZ[i]);
			}
		}
		fclose (pFile);
	}
	else
		printf("can't open kernels.txt\n");

	if (model == 2)
	{
		testSpatial((int)Nx, (int)Ny, 1, (int)Neval, (int)Ntime, (int)nPad, stencilX, stencilY, 0);
	}
	if (model == 3)
	{
		testSpatial((int)Nx, (int)Ny, (int)Nz, (int)Neval, (int)Ntime, (int)nPad, stencilX, stencilY, stencilZ);
	}


	free(stencilX);
	free(stencilY);
	if (model == 3)
	{
		free(stencilZ);
	}

}

