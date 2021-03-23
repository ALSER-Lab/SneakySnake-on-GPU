/*
 * Copyright (c) <2017 - 2030>, ETH Zurich and Bilkent University
 * All rights reserved.
 *
 * Redistribution and use in source and binary forms, with or without modification,
 * are permitted provided that the following conditions are met:
 *
 * Redistributions of source code must retain the above copyright notice, this list
 * of conditions and the following disclaimer.
 * - Redistributions in binary form must reproduce the above copyright notice, this
 *   list of conditions and the following disclaimer in the documentation and/or other
 *   materials provided with the distribution.
 * - Neither the names of the ETH Zurich, Bilkent University,
 *   nor the names of its contributors may be
 *   used to endorse or promote products derived from this software without specific
 *   prior written permission.
 *
 * THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
 * "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
 * LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
 * A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR
 * CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL,
 * EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO,
 * PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
 * PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF
 * LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING
 * NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
 * SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

  Authors: 
  Mohammed Alser
	  mohammed.alser AT inf DOT ethz DOT ch
  Date:
  September 22nd, 2019
*/

#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include "stdio.h"
#include <time.h>
#include <unistd.h>
//#include "cuPrintf.cu"

//Your reads and refs should be files with size of 4 * 32 * 512 = 65536 lines
// /usr/local/cuda-10.1/bin/nvcc -D Nuints=8 -o Snake-on-GPU Snake-on-GPU.cu
//./Snake-on-GPU `head -n 1 ../Datasets/ERR240727_1_E2_30million.txt | awk '{print length($1)}'`  ../Datasets/ERR240727_1_E2_30million.txt  `wc -l  ../Datasets/ERR240727_1_E2_30million.txt|awk '{print $1}'`


#define warp_size 32 //how many warps per streaming multiprocessor
#define SharedPartDevice 64
#define FULL_MASK 0xffffffff //contrary to just 0
//#define NBytes 8
#define NBytes Nuints
#define NBytes Nuints //number of bytes of shared memory that each thread gets access to (will store his read), set by makefile
#define PRINT 1 //print 0 will disable print, print 1 enable it

#define Number_of_Diagonals 9 //2*e+1, hardcoded, but will be overwritten at function call
//#define F_ErrorThreshold 10
#define F_ReadLength 100 //cannot change in this implementation, is assumed constant

// #define NBytes 8

#define BitVal(data,y) ( (data>>y) & 1)      /** Return Data.Y value   **/ //read bit from uint
#define SetBit(data,y)    data |= (1 << y)    /** Set Data.Y   to 1    **/ //write bit 1 to uint

// __device__ int popcount(int v) {
//     v = v - ((v >> 1) & 0x55555555);                // put count of each 2 bits into those 2 bits
//     v = (v & 0x33333333) + ((v >> 2) & 0x33333333); // put count of each 4 bits into those 4 bits
//     return ((v + (v >> 4) & 0xF0F0F0F) * 0x1010101) >> 24;
// }
// int popcount_Host(int v) {
//     v = v - ((v >> 1) & 0x55555555);                // put count of each 2 bits into those 2 bits
//     v = (v & 0x33333333) + ((v >> 2) & 0x33333333); // put count of each 4 bits into those 4 bits
//     return ((v + (v >> 4) & 0xF0F0F0F) * 0x1010101) >> 24;
// }

//__global__ void SneakySnake(uint* F_ReadSeq, uint* F_RefSeq, uint* Ftest_ReadSeq, uint* Ftest_RefSeq, int F_Number_of_Uints_inside_each_read, int F_Number_of_Reads_inside_each_cacheline, int F_Number_of_warps_inside_each_block,  int F_Number_of_blocks_inside_each_kernel, int* F_Results, int* Ftest_Results, int F_ErrorThreshold)
__global__ void SneakySnake(uint* F_ReadSeq, uint* F_RefSeq, int F_Number_of_Uints_inside_each_read, int F_Number_of_Reads_inside_each_cacheline, int F_Number_of_warps_inside_each_block,  int F_Number_of_blocks_inside_each_kernel, int* Ftest_Results, int F_ErrorThreshold, int NumReads2)
{

	// __shared__ uint SharedMemRefSeq[SharedPartDevice];

	int tid = threadIdx.x + blockIdx.x * blockDim.x; //get unique number of thread, each thread occupies his own set of memory
	if(tid>=NumReads2) //only need one thread per read
		return;
	//printf("%d",tid);

  // const int NBytes = 8; //each thread has only 1 read, so readSperThread might be misleading. However, each read will occupy less than 8*32 = 256 bits (128 ATCG pairs) so we need to somehow store that
  uint ReadsPerThread[NBytes];
  uint RefsPerThread[NBytes];

  #pragma unroll //loop unrolling => allows to use vector/array processor structure
  for (int i = 0; i < NBytes; i++) //read memory that belongs to thread, F_ReadSeq is full read sequence with all different reads stored next to each other in 8 bytes each
  {
      ReadsPerThread[i] = F_ReadSeq[tid*NBytes + i];
      RefsPerThread[i] = F_RefSeq[tid*NBytes + i];

#if PRINT
			if(tid == 0)
			{
				printf("Read=%08x\t Ref=%08x\n", ReadsPerThread[i], RefsPerThread[i] );
			}
#endif

  }


////////////////////////////////////// Test: Reading from global memory to a reg, write back to global mem /////////////////////////////
  // uint readedReadSeq;
	// readedReadSeq = F_ReadSeq[tid];
	// Ftest_ReadSeq[tid] = readedReadSeq;
  //
  // uint readedRefSeq;
  // readedRefSeq = F_RefSeq[tid];
  // Ftest_RefSeq[tid] = readedRefSeq;

////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////////



  // if ((tid%1024) < SharedPartDevice)
	// {
	// 	SharedMemRefSeq[(tid%1024)] = F_RefSeq[(tid%1024)];
	// 	Ftest_RefSeq[(tid%1024)] = SharedMemRefSeq[(tid%1024)];
	// }

	// __syncthreads();


  /////////////////////////////////////////////////////////////////////////////
  Ftest_Results[tid] = 1; //standard test result flag (probably means something went badly if unchanged)

  uint ReadCompTmp = 0x00000000; //building the SNR graph is done by bitwise comparison (xor) between shifted bits (always shifted by 2 per error) in the reference and the read.
  uint RefCompTmp = 0x00000000; //Read/Ref Comp hold the combined bits, since some bits are shifted out and some are shifted into new uint structures
  uint DiagonalResult = 0x00000000;//?

  uint ReadTmp1 = 0x00000000;//used to construct combined CompTemp, since shifting will lose trailing bits and introduce 0 as leading instead of the proper ones
  uint ReadTmp2 = 0x00000000;

  uint RefTmp1 = 0x00000000;//used to construct combined CompTemp, since shifting will lose trailing bits and introduce 0 as leading instead of the proper ones
  uint RefTmp2 = 0x00000000;

  uint CornerCase = 0x00000000;//?

  //int localCounter[(2*F_ErrorThreshold)+1] = {0}; //only single local counter is needed at once
  int localCounter= 0; //local counter to get count of single escape segment and compare to so far maximum value
  int localCounterMax=0; //"so far" maximum counter for epoch length at a checkpoint
  // int globalCounter_ref = 0; //just to find out which one of 8 uints we are using.
  int globalCounter = 0; //counts the full length that has been traversed in the SNR problem (includes obstacles?)

  int Max_leading_zeros = 0; //what is the difference to localCounterMax?

  // int Is_Edit = 0;
  // int Which_diag = 0;
  //int localErr = 0;
  int AccumulatedErrs = 0; //the lower bound of sum of all errors of a given read. If surpasses ErrorThreashold => read is a bad match

  // int ShiftValue_2Ref = 0;
  int ShiftValue = 0;// might be a general offset of both reference and read
  // int ShiftCorrection = 0;

  int Diagonal = 0;//?

  // uint tmpEdits = 0x00000000;

  // int j_ref = 0;
  int j = 0; //specifying the j-th uint that we are reading in each read-ref comparison (can be from 0 to 7)

  // int TmpPrint = 0;

  while ( (j < 7) && (globalCounter < 200)) //iterates over all registers to access whole read, when 100 characters/whole read have been read it breaks off, j<=6 since always two refs are read
  {

#if PRINT
          if(tid == 0)
          {
            printf("#############\n");
          }
#endif

    Diagonal = 0; //counts the different HRT for display


    RefTmp1 = RefsPerThread[j] << ShiftValue; //SharedMemRefSeq[ ( ((tid%1024)%8) * 8) + j_ref] << ShiftValue_2Ref;
    RefTmp2 = RefsPerThread[j + 1] >>  32 - ShiftValue; // SharedMemRefSeq[ ( ((tid%1024)%8) * 8) + j_ref+1] >>  32 - ShiftValue_2Ref;

#if PRINT
          if(tid == 0)
          {
            printf("#Refs:\n");

            printf("RefNSh=%08x \t Sh=%d \t FTmp1=%08x\n", RefsPerThread[j], ShiftValue, RefTmp1);

            printf("RefNSh=%08x \t Sh=%d \t FTmp2=%08x\n\n", RefsPerThread[j + 1], 32 - ShiftValue, RefTmp2);
          }
#endif

    ReadTmp1 = ReadsPerThread[j] << ShiftValue;
    ReadTmp2 = ReadsPerThread[j + 1] >>  32 - ShiftValue;

#if PRINT
          if(tid == 0)
          {
            printf("#Main: j=%d\n", j);

            printf("NShJ=%08x \t Sh=%d \t RTmp1=%08x\n", ReadsPerThread[j], ShiftValue, ReadTmp1);

            printf("NShJ+1=%08x \t Sh=%d \t RTmp2=%08x\n", ReadsPerThread[j+1], 32 - ShiftValue, ReadTmp2);
          }
#endif

    ReadCompTmp = ReadTmp1 | ReadTmp2;
    RefCompTmp = RefTmp1 | RefTmp2;
    DiagonalResult = ReadCompTmp ^ RefCompTmp; //main HRT, no offset in either direction (deletions&insertions)
   // localCounter[Diagonal] = __clz(DiagonalResult);
	localCounterMax = __clz(DiagonalResult); //count leading zeros

#if PRINT
			    if(tid == 0)
          {
            printf("RC=%08x \nFC=%08x \nDR=%08x \nD=%d \tLC[%d]=%d\n\n", ReadCompTmp, RefCompTmp, DiagonalResult, Diagonal, Diagonal, localCounterMax);
          }
#endif

//////////////////// Upper diagonals /////////////////////

#if PRINT
          if(tid == 0)
          {
              printf("#upper\n");
          }
#endif

    for(int e = 1; e <= F_ErrorThreshold; e++)
    {
      Diagonal += 1;
      CornerCase = 0x00000000;
      if (  (j == 0)  &&  (  (ShiftValue - (2*e))  < 0 )  )
      {
        ReadTmp1 = ReadsPerThread[j] >> ( (2*e) - ShiftValue );
        ReadTmp2 = 0x00000000;

        ReadCompTmp = ReadTmp1 | ReadTmp2;
        RefCompTmp = RefTmp1 | RefTmp2;

        DiagonalResult = ReadCompTmp ^ RefCompTmp;//weird name since it is not main diagonal. Just comparison really

        CornerCase = 0x00000000;
        for(int Ci = 0; Ci < (2*e) - ShiftValue; Ci++)
        {
            SetBit(CornerCase, 31 - Ci);//Fill with 1's since corne case are obstacles
        }

				DiagonalResult  = DiagonalResult | CornerCase;
        localCounter = __clz(DiagonalResult);

      }
      else if ( (ShiftValue - (2*e) ) < 0 )//No need for cornercase here
      {
        ReadTmp1 = ReadsPerThread[j-1] << 32 - ( (2*e) - ShiftValue );
        ReadTmp2 = ReadsPerThread[j] >> (2*e) - ShiftValue;

        ReadCompTmp = ReadTmp1 | ReadTmp2;
        RefCompTmp = RefTmp1 | RefTmp2;

        DiagonalResult = ReadCompTmp ^ RefCompTmp;

        localCounter = __clz(DiagonalResult);

      }
      else
      {
        ReadTmp1 = ReadsPerThread[j] <<  ShiftValue - (2*e);
        ReadTmp2 = ReadsPerThread[j+1] >> 32 - (ShiftValue - (2*e) ) ;

        ReadCompTmp = ReadTmp1 | ReadTmp2;
        RefCompTmp = RefTmp1 | RefTmp2;

        DiagonalResult = ReadCompTmp ^ RefCompTmp;

        localCounter = __clz(DiagonalResult);

      }
		if (localCounter>localCounterMax)
			localCounterMax=localCounter; //update to longest escape segment
#if PRINT
			if(tid == 0)
			{
					printf("j=%d, e=%d, sh=%d\n", j, e, ShiftValue - (2*e));
					printf("NShJ=%08x \t RTmp1=%08x\n", ReadsPerThread[j], ReadTmp1);
					printf("NShJ+1=%08x \t RTmp2=%08x\n", ReadsPerThread[j+1], ReadTmp2);
					printf("CC=%08x\n", CornerCase);
					printf("RC=%08x \nFC=%08x \nDR=%08x \nDN=%d \t LC[%d] = %d\n\n", ReadCompTmp, RefCompTmp, DiagonalResult, Diagonal, Diagonal, localCounter);
					printf("\n");
			}
#endif

    }


/*
    sh = shift
    up = upper diagonal
    RC = ReadCompTmp
    FC = RefCompTmp
    D = DiagonalResult
    DN = diagonal
    LC = localCounter
*/

//////////////////// Lower diagonals /////////////////////

#if PRINT
		        if(tid == 0)
            {
                printf("#lower\n");
            }
#endif

    for(int e = 1; e <= F_ErrorThreshold; e++)
    {
		Diagonal += 1;
		CornerCase = 0x00000000;
		if ( j<5)//  ( (globalCounter + ShiftValue + (2*e) + 32) < 200) ) //no need for cornercase
		{
			//printf("HI1");
			if ( (ShiftValue + (2*e) )  < 32)//shift less than 32 bit
			{
			  ReadTmp1 = ReadsPerThread[j] << ShiftValue + (2*e);
			  ReadTmp2 = ReadsPerThread[j+1] >> 32 - ( ShiftValue + (2*e) );
						// ReadTmp2 = 0x00000000;

						ReadCompTmp = ReadTmp1 | ReadTmp2;
						RefCompTmp = RefTmp1 | RefTmp2;

						DiagonalResult = ReadCompTmp ^ RefCompTmp;
			  localCounter = __clz(DiagonalResult);

			}
			else //shift more than 32 bits
			{
				//printf("HI2");
			  ReadTmp1 = ReadsPerThread[j+1] << ( ShiftValue + (2*e) ) % 32;
			  ReadTmp2 = ReadsPerThread[j+2] >>  32 - ( ( ShiftValue + (2*e) ) % 32 );

			  ReadCompTmp = ReadTmp1 | ReadTmp2;
			  RefCompTmp = RefTmp1 | RefTmp2;

			  DiagonalResult = 0xffffffff;//ReadCompTmp ^ RefCompTmp; //no clue what this does

			  DiagonalResult = ReadCompTmp ^ RefCompTmp;

			  localCounter = __clz(DiagonalResult);
			}
		}
		else //corner case
		{
			//printf("HI3");
			ReadTmp1 = ReadsPerThread[j] << ShiftValue + (2*e);
			ReadTmp2 = ReadsPerThread[j+1] >>   32 - ( ShiftValue + (2*e) );

			ReadCompTmp = ReadTmp1 | ReadTmp2;
			RefCompTmp = RefTmp1 | RefTmp2;
			DiagonalResult = ReadCompTmp ^ RefCompTmp;

			CornerCase = 0x00000000;
			if ((globalCounter+32)>200 ) {//corner case, cannot be identified with j, but rather with globalCounter. Case of overflow without insertions
			
				for(int Ci = ((globalCounter+32)-200); Ci < (((globalCounter+32)-200)+ 2*e); Ci++)
				{
				  SetBit(CornerCase, Ci);
				}
			}

			else if ((globalCounter+32)>=(200- (2*e))){//case of overflow with insertions
			
				for(int Ci = 0; Ci < (2*e); Ci++)
				{
				  SetBit(CornerCase, Ci);
				}
			}
			DiagonalResult = DiagonalResult | CornerCase;
			
			localCounter = __clz(DiagonalResult);
      }
	  
	  if (localCounter>localCounterMax)
			localCounterMax=localCounter;//update counter

#if PRINT
			if(tid == 0)
			{
				// printf("aaaaaaaaaa\n");
				printf("j=%d, e=%d, Sh=%d\n", j, e, ShiftValue + (2*e));
				printf("NShJ=%08x \t RTmp1=%08x\n", ReadsPerThread[j], ReadTmp1);
				printf("NShJ+1=%08x \t RTmp2=%08x\n", ReadsPerThread[j+1], ReadTmp2);
				printf("CC=%08x\n", CornerCase);
				printf("RC=%08x \nFC=%08x \nDR=%08x \nDN=%d \t LC[%d] = %d\n\n", ReadCompTmp, RefCompTmp, DiagonalResult, Diagonal, Diagonal, localCounter);
				printf("\n");
			}
#endif

    }

    /*
    CC = CornerCase
        sh = shift
        up = upper diagonal
        RC = ReadCompTmp
        FC = RefCompTmp
        D = DiagonalResult
        DN = diagonal
        LC = localCounter
    */

    Max_leading_zeros = 0;
    // Is_Edit = 0;
    // Which_diag = 0;


	if ( (j == 6) && ( ((localCounterMax/2)*2) >= 8)  )//If flawless ending => full last uint without errors
	{
		Max_leading_zeros = 8;
		// if ( (Max_leading_zeros != 8) && (tmp > 0) )
		// {
		//     Is_Edit = 1;
		//     Which_diag = tmp;
		// }
		break;
	}
	else if( ((localCounterMax/2)*2) > Max_leading_zeros)
	{
		Max_leading_zeros = ((localCounterMax/2)*2); //Not flawless ending, but could still describe full uint (but not last in the memory)
		// if (tmp > 0)
		// {
		//     Is_Edit = 1;
		//     Which_diag = tmp;
		// }
	}
    

    // int Considered_Edits = 0;
		//
    // if ( (Is_Edit == 1) && (Which_diag <= (Number_of_Diagonals/2) ) )
    // {
    //   Considered_Edits = Which_diag;
    // }
    // else if(Is_Edit == 1)
    // {
    //   Considered_Edits = Which_diag - (Number_of_Diagonals/2);
    // }


    if ( ( (Max_leading_zeros/2) < 16) && (j < 5) ) //not full possible 16 characters => add error
    {
      AccumulatedErrs += 1;
    }
    else if (  (j == 6) && ( (Max_leading_zeros/2) < 4) ) //100*2/32 = 6.25 => last (7th) uint will be pretty empty => check only for 100-6*32/2 = 4 characters => if reaches end then no error added
    {
      AccumulatedErrs += 1;
    }
    // else if ( ( (Max_leading_zeros/2) == 16) && (Is_Edit == 1) && (j < 5) )
    // {
    //   AccumulatedErrs += 1;
    // }

#if PRINT
            if(tid == 0)
            {
              printf("Diag finished\n");
							printf("Max=%d \n AccErr=%d\n", Max_leading_zeros, AccumulatedErrs);
              // printf("Is_Edit=%d \t Wh=%d \t Max=%d \n AccErr=%d\n", Is_Edit, Which_diag, Max_leading_zeros, AccumulatedErrs);
            }
#endif

    if(AccumulatedErrs > F_ErrorThreshold)
    {
      Ftest_Results[tid] = 0; //rejected
      break;
    }


    if(ShiftValue + Max_leading_zeros + 2 >= 32) //reached end of uint => increment for next uint (also if a single obstacle is hit right at the end)
    {
      j += 1;
      // j_ref += 1;
    }

    // ShiftValue_2Ref = (ShiftValue_2Ref + Max_leading_zeros + 2) %32;
    if (Max_leading_zeros == 32)
    {
			globalCounter += Max_leading_zeros; //no obstacles hit
    }
    else
    {
        ShiftValue = ((ShiftValue + Max_leading_zeros + 2) % 32);
				globalCounter += (Max_leading_zeros + 2);//obstacles hit => +2 extra
    }



#if PRINT
            if(tid == 0)
            {
              printf("GC=%d\n", globalCounter);
              printf("Expected shift = %d\n\n\n", ShiftValue);
            }
#endif

  }
// __syncthreads(); //would wait for other threads to join, however, since nothing is done here unnecessary
}

void cudaCheckError(cudaError_t cudaStatus, const char* err)
{
    if(cudaStatus != cudaSuccess)
    {
        fprintf(stderr, err);
        cudaDeviceReset();
       exit(EXIT_FAILURE);
    }
}


int main(int argc, const char * const argv[])
{
	if (argc != 4){
		printf("Incorrect arguments..\n./Snake-on-GPU [ReadLength] [ReadandRefFile] [#reads]\n");
		exit(-1);
	}

	// int DebugMode=atoi(argv[1]);//For me is always 1; Never debugging :-D
	// int GridSize=atoi(argv[2]);//I basically never used this variable. Just left it for consistance of inputs with the c code.
	// int KmerSize=atoi(argv[3]);//This is the size of the sliding window (usually a multiples of ReadLength)
	int ReadLength = atoi(argv[1]);//in my inputs, it is always 100. Just for the generality we keep it as a variable
	int NumReads = atoi(argv[3]); // Number of reads
	//int F_ErrorThreshold = atoi(argv[2]);
	// int NumberOfFilesLines = atoi(argv[7]);//This variable shows the total number of readed lines from the input
	// int IterationNo= atoi(argv[8]);//Mohammed iterates at least IterationNo times inside his function. Not sure why!
	// int Concurrent_Lines_Reading = atoi(argv[9]);//This was originally used to show the number of concurrent lines

	// int Cache_line_size = 1024; //in bits
	// int Size_of_each_read = 256; //in bits
	int Size_of_uint_in_Bit = 32; //in Bits 
	// int Size_of_uint_in_Byte = (int)sizeof(uint);

	//uint print = 0x00000001;
	//printf ("%08x\n ", print);

	FILE * fp;
	char * line = NULL;
	size_t len = 0;
	ssize_t read;
	char *p;//when reading each char_basepair from the file, we read it into the p.

	int Number_of_Uints_inside_each_read = 8;
	int Number_of_Reads_inside_each_cacheline = 4;
	int Number_of_warps_inside_each_block = 1; //assuming that the block size is 1024 we have 32 warp inside each block! (Now is 1 for testing)
	//int Number_of_blocks_inside_each_kernel = 512;
	int Concurrent_threads_In_Block = warp_size * Number_of_warps_inside_each_block;
	int Number_of_blocks_inside_each_kernel = ceil(NumReads / Concurrent_threads_In_Block);

	//int Concurrent_threads_In_Block = Number_of_Reads_inside_each_cacheline * Number_of_warps_inside_each_block;
	int F_ErrorThreshold =0;
	// int Read_number_inside_each_cacheline = 0; //from 0 to 4
	// int Uint_number_inside_each_read = 0; //from 0 to 8
	// int Bit_number_inside_each_uint = 0; //from 0 to 32

	//printf("Cache_line_size = %d\nSize_of_each_read = %d\nSize_of_uint_in_Bit = %d\nSize_of_uint_in_Byte = %d\nNumber_of_Reads_inside_each_cacheline = %d\nNumber_of_Uints_inside_each_read = %d\nNumber_of_warps_inside_each_block = %d\nRead_number_inside_each_cacheline = %d\nUint_number_inside_each_read = %d\nBit_number_inside_each_uint = %d\n", Cache_line_size, Size_of_each_read, Size_of_uint_in_Bit, Size_of_uint_in_Byte, Number_of_Reads_inside_each_cacheline, Number_of_Uints_inside_each_read, Number_of_warps_inside_each_block, Read_number_inside_each_cacheline, Uint_number_inside_each_read, Bit_number_inside_each_uint);
	int loopPar = 0;
	for (loopPar =0; loopPar<=10;loopPar++) {
		F_ErrorThreshold=(loopPar*ReadLength)/100;

		int devID;
		cudaDeviceProp deviceProps;

		int device_count;
		cudaCheckError(cudaGetDeviceCount(&device_count), "Couldn't get device count!");

		if (device_count == 0)
		{
			fprintf(stderr, "gpuDeviceInit() CUDA error: no devices supporting CUDA.\n");
			exit(EXIT_FAILURE);
		}

		devID = 0;
		cudaCheckError(cudaSetDevice(devID), "Couldn't set device!");
		cudaCheckError(cudaGetDeviceProperties(&deviceProps, devID), "Couldn't get Device Properties");
		printf("GPU Device %d: \"%s\" with compute capability %d.%d\n\n", devID, deviceProps.name, deviceProps.major, deviceProps.minor);

		//cudaDeviceReset();
		///////////required arrays inside the host
		uint* ReadSeq;
		//ReadSeq = (uint * ) calloc(((NumReads * ReadLength * 2) + 8*sizeof(uint)) / 8*sizeof(uint), sizeof(uint));
		ReadSeq = (uint * ) calloc(NumReads * 8, sizeof(uint));
		uint* RefSeq;
		RefSeq = (uint * ) calloc(NumReads * 8, sizeof(uint));
		///////////////////////////////////////////////////  Our memory on the GPU side //////////////////////////////////////////////////////////////
		//////////Required arrays in the device
		uint* Dev_ReadSeq;
		//Dev_ReadSeq = (uint * ) calloc(UintsReadsWarpsBlocks, sizeof(uint));
		uint* Dev_RefSeq;
		//Dev_RefSeq = (uint * ) calloc(UintsReadsWarpsBlocks, sizeof(uint));
		int* Dev_Results;
		//Dev_Results = (int *) calloc(resultSize, sizeof(int));
		/////////Mallocing on the device side
		//cudaMalloc((uint**)&Dev_ReadSeq, sizeof(uint)*UintsReadsWarpsBlocks);
		//cudaMalloc((uint**)&Dev_RefSeq, sizeof(uint)*UintsReadsWarpsBlocks);
		//cudaMalloc((int**)&Dev_Results, sizeof(int)*resultSize);
		cudaMalloc((uint**)&Dev_ReadSeq, (NumReads * 8 * sizeof(uint)));
		cudaMalloc((uint**)&Dev_RefSeq, (NumReads * 8 * sizeof(uint)));
		cudaMalloc((int**)&Dev_Results, NumReads * sizeof(int));

		////////////////////////////////////////////////// test purposes     ///////////////////////////////////////////////////////////////
		/*uint* Dtest_ReadSeq;
		Dtest_ReadSeq = (uint * ) calloc(UintsReadsWarpsBlocks, sizeof(uint));
		uint* Dtest_RefSeq;
		Dtest_RefSeq = (uint * ) calloc(UintsReadsWarpsBlocks, sizeof(uint));
		cudaMalloc((uint**)&Dtest_ReadSeq, sizeof(uint)*UintsReadsWarpsBlocks);
		cudaMalloc((uint**)&Dtest_RefSeq, sizeof(uint)*UintsReadsWarpsBlocks);*/

		int* Dtest_Results;
		//Dtest_Results = (int *) calloc(resultSize, sizeof(int));
		cudaMalloc((int**)&Dtest_Results, NumReads * sizeof(int));

		////////////////////////////////////////////////// Final results    ///////////////////////////////////////////////////////////////
		/*uint* DFinal_ReadSeq;
		DFinal_ReadSeq = (uint * ) calloc(UintsReadsWarpsBlocks, sizeof(uint));
		uint* DFinal_RefSeq;
		DFinal_RefSeq = (uint * ) calloc(UintsReadsWarpsBlocks, sizeof(uint));*/

		int* DFinal_Results;
		//DFinal_Results = (int * ) calloc(resultSize, sizeof(int));
		DFinal_Results = (int * ) calloc(NumReads, sizeof(int));
		/////////////////////////////////////////////////////////////////////////////////////////////////////////////////

		//printf("aaaa = %d\n", ((20%(Size_of_uint_in_Bit/2)) * 2));

		// uint test = 0x00000000;
		// test = SetBit(test, 31 - 6);
		// printf("%08x\n", test);
		int tokenIndex=1;
		fp = fopen(argv[2], "r");
		if (!fp){
			printf("Sorry, the file does not exist or you do not have access permission\n");
			return 0;
		}
		for(int this_read = 0; this_read < NumReads; this_read++){
			read = getline(&line, &len, fp);
			tokenIndex=1;
			for (p = strtok(line, "\t"); p != NULL; p = strtok(NULL, "\t"))
			{
				if (tokenIndex==1)
				{
					for (int j = 0; j < ReadLength; j++)
					{
						if(p[j] == 'A')
						{
							//do nothing (this is like storing 00)
						}
						else if (p[j] == 'C')
						{
							ReadSeq[((j*2/Size_of_uint_in_Bit) + this_read * NBytes)] = SetBit(ReadSeq[((j*2/Size_of_uint_in_Bit) + this_read * NBytes)], 31 - ((j%(Size_of_uint_in_Bit/2)) * 2 + 1));
						}
						else if (p[j] == 'G')
						{
							ReadSeq[((j*2/Size_of_uint_in_Bit) + this_read * NBytes)] = SetBit(ReadSeq[((j*2/Size_of_uint_in_Bit) + this_read * NBytes)], 31 - ((j%(Size_of_uint_in_Bit/2)) * 2));
						}
						else if (p[j] == 'T')
						{
							ReadSeq[((j*2/Size_of_uint_in_Bit) + this_read * NBytes)] = SetBit(ReadSeq[((j*2/Size_of_uint_in_Bit) + this_read * NBytes)], 31 - ((j%(Size_of_uint_in_Bit/2)) * 2));

							ReadSeq[((j*2/Size_of_uint_in_Bit) + this_read * NBytes)] = SetBit(ReadSeq[((j*2/Size_of_uint_in_Bit) + this_read * NBytes)], 31 - ((j%(Size_of_uint_in_Bit/2)) * 2 + 1));
						}
						//printf("%c",p[j]);
						//printf(" %08x", ReadSeq[((j*2/Size_of_uint_in_Bit) + this_read * NBytes)]);
					}
				}
				else if(tokenIndex==2)
				{
					for (int j = 0; j < ReadLength; j++)
					{
						if(p[j] == 'A')
						{
							//do nothing (this is like storing 00)
						}
						else if (p[j] == 'C')
						{
							RefSeq[((j*2/Size_of_uint_in_Bit) + this_read * NBytes)] = SetBit(RefSeq[((j*2/Size_of_uint_in_Bit) + this_read * NBytes)], 31 - ((j%(Size_of_uint_in_Bit/2)) * 2 + 1));
						}
						else if (p[j] == 'G')
						{
							RefSeq[((j*2/Size_of_uint_in_Bit) + this_read * NBytes)] = SetBit(RefSeq[((j*2/Size_of_uint_in_Bit) + this_read * NBytes)], 31 - ((j%(Size_of_uint_in_Bit/2)) * 2));
						}
						else if (p[j] == 'T')
						{
							RefSeq[((j*2/Size_of_uint_in_Bit) + this_read * NBytes)] = SetBit(RefSeq[((j*2/Size_of_uint_in_Bit) + this_read * NBytes)], 31 - ((j%(Size_of_uint_in_Bit/2)) * 2));

							RefSeq[((j*2/Size_of_uint_in_Bit) + this_read * NBytes)] = SetBit(RefSeq[((j*2/Size_of_uint_in_Bit) + this_read * NBytes)], 31 - ((j%(Size_of_uint_in_Bit/2)) * 2 + 1));
						}
						//printf("%c",p[j]);
						//printf(" %08x", RefSeq[((j*2/Size_of_uint_in_Bit) + this_read * NBytes)]);
					}
				}
				tokenIndex=tokenIndex+1;
			//printf("\n");
			}
		}
	/*	for(int this_read = 0; this_read < 15; this_read++){
		printf(" %08x", ReadSeq[this_read]);
		}*/
		fclose(fp);

		

		cudaEvent_t start, stop;
		cudaEventCreate(&start);
		cudaEventCreate(&stop);


		cudaEventRecord(start);
		
		//cudaMemcpy(Dev_ReadSeq, ReadSeq, sizeof(uint)*UintsReadsWarpsBlocks, cudaMemcpyHostToDevice);
		//cudaMemcpy(Dev_RefSeq, RefSeq, sizeof(uint)*UintsReadsWarpsBlocks, cudaMemcpyHostToDevice);
		//cudaMemcpy(Dev_Results, Results, sizeof(int)*resultSize, cudaMemcpyHostToDevice);
		cudaMemcpy(Dev_ReadSeq, ReadSeq, NumReads * 8 * sizeof(uint), cudaMemcpyHostToDevice);
		cudaMemcpy(Dev_RefSeq, RefSeq, NumReads * 8 * sizeof(uint), cudaMemcpyHostToDevice);
		//cudaMemcpy(Dev_Results, Results, sizeof(int)*NumReads, cudaMemcpyHostToDevice);

		// int accepted = 0;
		// for(int i = 0; i < resultSize; i++)
		// {
		//   if(DFinal_Results[i] == 1)
		//     accepted += 1;
		//   // printf("%d \t %d\n", i+1, DFinal_Results[i]);
		// }
		//
		// printf("E: \t 4 \t Accepted: \t %10d \t Rejected: \t %10d\n", accepted, resultSize - accepted);

		
		//SneakySnake<<<Number_of_blocks_inside_each_kernel,Concurrent_threads_In_Block>>>(Dev_ReadSeq, Dev_RefSeq, Dtest_ReadSeq, Dtest_RefSeq, Number_of_Uints_inside_each_read, Number_of_Reads_inside_each_cacheline, Number_of_warps_inside_each_block,  Number_of_blocks_inside_each_kernel, Dev_Results, Dtest_Results, F_ErrorThreshold);
		SneakySnake<<<Number_of_blocks_inside_each_kernel,Concurrent_threads_In_Block>>>(Dev_ReadSeq, Dev_RefSeq, Number_of_Uints_inside_each_read, Number_of_Reads_inside_each_cacheline, Number_of_warps_inside_each_block,  Number_of_blocks_inside_each_kernel, Dtest_Results, F_ErrorThreshold, NumReads);

		cudaDeviceSynchronize();

		// cudaMemcpy(DFinal_ReadSeq, Dtest_ReadSeq, sizeof(uint)*UintsReadsWarpsBlocks, cudaMemcpyDeviceToHost);
		// cudaMemcpy(DFinal_RefSeq, Dtest_RefSeq, sizeof(uint)*UintsReadsWarpsBlocks, cudaMemcpyDeviceToHost);
		cudaMemcpy(DFinal_Results, Dtest_Results, sizeof(int)*NumReads, cudaMemcpyDeviceToHost);

		cudaEventRecord(stop);
		cudaEventSynchronize(stop);

		float milliseconds = 0;
		cudaEventElapsedTime(&milliseconds, start, stop);

		int accepted = 0;
		for(int i = 0; i < NumReads; i++)
		{
		if(DFinal_Results[i] == 1)
		  accepted += 1;
		 //printf("%d \t %d\n", i+1, DFinal_Results[i]);
		//printf("%d\n", DFinal_Results[i]);
		}

		printf("E: \t %d \t Snake-on-GPU: \t %5.4f \t Accepted: \t %10d \t Rejected: \t %10d\n", F_ErrorThreshold, milliseconds, accepted, NumReads - accepted);


		// printf("#############    We are printing readed back (Copied inside GPU) ReadSeq in CPU side  ###############\n");
		// for(int i = 0; i < 8; i++)
		// {
		// 		printf("%08x\n", DFinal_ReadSeq[i]);
		// }
		// printf("##########   We are printing readed back (Copied inside GPU) RefSeq in CPU side #######################\n");
		// for(int i = 0; i < 8; i++)
		// {
		// 	printf("%08x\n", DFinal_RefSeq[i]);
		// }
	}
	return 0;
}
