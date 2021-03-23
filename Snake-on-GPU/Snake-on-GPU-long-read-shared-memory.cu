/*
 * Copyright (c) <2021 - 2030>, ETH Zurich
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
 * - Neither the names of the ETH Zurich,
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
  Nicolas Menet
	  menetn@ethz.ch
  Date:
  February 18th, 2021
*/
#include <stddef.h>
#include <stdlib.h>
#include <string.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include "stdio.h"
#include <time.h>
#include <unistd.h>
#include <cstdint>
#define uint std::uint32_t

#define PRINT 0 //print 0 will disable print, print 1 enable it, print 2 allows information about individual rows to be leaked and print
#define SNR 0 //SNR 0 will disable the storage of a SNR graph to a file, 1 will enable it

//#define BitVal(data,y)      ((data>>y) & 1)    // Return Data.Y value
#define SetBit(data,y)     (data |= (1 << y))    // Set Data.Y   to 1
//#define UnsetBit(data,y)  (data &= ~(1 << y))    // Set Data.Y   to 0

#define bpBits 4
#define bpInUint (8*((int) sizeof(uint))/bpBits) //number of basepairs in uint (using a 4 bit encoding)

    #define UINT_TO_BINARY_PATTERN "%c%c%c%c%c%c%c%c %c%c%c%c%c%c%c%c %c%c%c%c%c%c%c%c %c%c%c%c%c%c%c%c"
    #define UINT_TO_BINARY(uint)  \
	(uint & 0x80000000 ? '1' : '0'), \
	(uint & 0x40000000 ? '1' : '0'), \
	(uint & 0x20000000 ? '1' : '0'), \
	(uint & 0x10000000 ? '1' : '0'), \
	(uint & 0x08000000 ? '1' : '0'), \
	(uint & 0x04000000 ? '1' : '0'), \
	(uint & 0x02000000 ? '1' : '0'), \
	(uint & 0x01000000 ? '1' : '0'), \
	(uint & 0x00800000 ? '1' : '0'), \
	(uint & 0x00400000 ? '1' : '0'), \
	(uint & 0x00200000 ? '1' : '0'), \
	(uint & 0x00100000 ? '1' : '0'), \
	(uint & 0x00080000 ? '1' : '0'), \
	(uint & 0x00040000 ? '1' : '0'), \
	(uint & 0x00020000 ? '1' : '0'), \
	(uint & 0x00010000 ? '1' : '0'), \
	(uint & 0x00008000 ? '1' : '0'), \
	(uint & 0x00004000 ? '1' : '0'), \
	(uint & 0x00002000 ? '1' : '0'), \
	(uint & 0x00001000 ? '1' : '0'), \
	(uint & 0x00000800 ? '1' : '0'), \
	(uint & 0x00000400 ? '1' : '0'), \
	(uint & 0x00000200 ? '1' : '0'), \
	(uint & 0x00000100 ? '1' : '0'), \
	(uint & 0x00000080 ? '1' : '0'), \
	(uint & 0x00000040 ? '1' : '0'), \
	(uint & 0x00000020 ? '1' : '0'), \
	(uint & 0x00000010 ? '1' : '0'), \
	(uint & 0x00000008 ? '1' : '0'), \
	(uint & 0x00000004 ? '1' : '0'), \
	(uint & 0x00000002 ? '1' : '0'), \
	(uint & 0x00000001 ? '1' : '0')

    #define UINT_TO_ACGT_PATTERN "%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c"
    #define UINT_TO_ACGT(uint)  \
    ((uint & 0xF0000000) == 0x00000000 ? 'A' : 0), \
    ((uint & 0xF0000000) == 0x20000000 ? 'C' : 0), \
    ((uint & 0xF0000000) == 0x10000000 ? 'G' : 0), \
    ((uint & 0xF0000000) == 0x30000000 ? 'T' : 0), \
    ((uint & 0x0F000000) == 0x00000000 ? 'A' : 0), \
    ((uint & 0x0F000000) == 0x02000000 ? 'C' : 0), \
    ((uint & 0x0F000000) == 0x01000000 ? 'G' : 0), \
    ((uint & 0x0F000000) == 0x03000000 ? 'T' : 0), \
    ((uint & 0x00F00000) == 0x00000000 ? 'A' : 0), \
    ((uint & 0x00F00000) == 0x00200000 ? 'C' : 0), \
    ((uint & 0x00F00000) == 0x00100000 ? 'G' : 0), \
    ((uint & 0x00F00000) == 0x00300000 ? 'T' : 0), \
    ((uint & 0x000F0000) == 0x00000000 ? 'A' : 0), \
    ((uint & 0x000F0000) == 0x00020000 ? 'C' : 0), \
    ((uint & 0x000F0000) == 0x00010000 ? 'G' : 0), \
    ((uint & 0x000F0000) == 0x00030000 ? 'T' : 0), \
    ((uint & 0x0000F000) == 0x00000000 ? 'A' : 0), \
    ((uint & 0x0000F000) == 0x00002000 ? 'C' : 0), \
    ((uint & 0x0000F000) == 0x00001000 ? 'G' : 0), \
    ((uint & 0x0000F000) == 0x00003000 ? 'T' : 0), \
    ((uint & 0x00000F00) == 0x00000000 ? 'A' : 0), \
    ((uint & 0x00000F00) == 0x00000200 ? 'C' : 0), \
    ((uint & 0x00000F00) == 0x00000100 ? 'G' : 0), \
    ((uint & 0x00000F00) == 0x00000300 ? 'T' : 0), \
    ((uint & 0x000000F0) == 0x00000000 ? 'A' : 0), \
    ((uint & 0x000000F0) == 0x00000020 ? 'C' : 0), \
    ((uint & 0x000000F0) == 0x00000010 ? 'G' : 0), \
    ((uint & 0x000000F0) == 0x00000030 ? 'T' : 0), \
    ((uint & 0x0000000F) == 0x00000000 ? 'A' : 0), \
    ((uint & 0x0000000F) == 0x00000002 ? 'C' : 0), \
    ((uint & 0x0000000F) == 0x00000001 ? 'G' : 0), \
    ((uint & 0x0000000F) == 0x00000003 ? 'T' : 0) \
	

//Function can be used for debugging, just prints a single uint in binary format on the command line.
__device__ void printBinary(uint number)
{
    printf(UINT_TO_BINARY_PATTERN, UINT_TO_BINARY(number));
}
//Function can be used for debugging, just prints a single uint in ACGT format on the command line.
__device__ void printACGT(uint number)
{
    printf(UINT_TO_ACGT_PATTERN, UINT_TO_ACGT(number));
}

//the pointers Dev_RefSeq, Dev_RefSeq point to the memory location where all reads (NumReads) are stored in respectively Number_of_Uints_inside_each_read uint blocks, the corresponding results
//will be stored in the memory location of Dev_Results with each read having one uint to store the errors. Atomic operations to these elements are needed in case several threads work on the same
//read since they share the same error counter. EscapeLength denotes a single int that is shared between all threads to get maximum escape segment length => determines next checkpoint
//singNetRout will only be allocated if SNR = 1 and is used to store the single net routing graph constructed by the algorithm
__global__ void SneakySnake(uint* Dev_ReadSeq, uint* Dev_RefSeq, int Number_of_Uints_inside_each_read, uint* Dev_Results, uint* singNetRout, int ErrThreshold)
{
    //threadIdx.x, blockIdx.x, blockDim.x, gridDim.x

    extern __shared__ uint shared[];//shared memory which should hold both read and reference
    //copy data from global memory to shared memory, to speed up process we use multithreading over all threads present in the block
    for (int i = (threadIdx.x*Number_of_Uints_inside_each_read)/blockDim.x; i < ((threadIdx.x+1)*Number_of_Uints_inside_each_read)/blockDim.x; i++){
    	shared[i] = Dev_ReadSeq[i + Number_of_Uints_inside_each_read * blockIdx.x];
	shared[i+Number_of_Uints_inside_each_read] = Dev_RefSeq[i + Number_of_Uints_inside_each_read * blockIdx.x]; 
    }
    //Update pointers to shared memory
    Dev_ReadSeq = shared;
    Dev_RefSeq = shared + Number_of_Uints_inside_each_read;
    //sets escapeLength inside shared_memory 
    uint* escapeLength = shared + 2 * Number_of_Uints_inside_each_read;//used for communication between threads to find next checkpoint, should always indicate longest escapesegment length 
    if (threadIdx.x == 0)
	    *escapeLength = 0;
    __syncthreads();    
#if PRINT
	if (threadIdx.x == 0)
		printf("DEBUG %d,%d: copied read and reference from global to shared memory \n", threadIdx.x, blockIdx.x);
#endif

#if PRINT
    	printf("DEBUG %d,%d: running kernel with thread %d/%d in block %d/%d \n", threadIdx.x, blockIdx.x, threadIdx.x, blockDim.x, blockIdx.x, gridDim.x);
#endif
    //load all variables to shared memory for easier access
    int AccumulatedErrs = 0;//errors over whole read, set by all threads to avoid another synchronization and used to detect early finish of function

    int start = 0;///where the read starts
    int end = Number_of_Uints_inside_each_read;//where it ends


#if PRINT
	printf("DEBUG %d,%d: read/ref go from %d to %d \n", threadIdx.x, blockIdx.x, start, end);
#endif

    int checkpoint = 0;//location of last checkpoint given in base pairs (within given read). Always set to base pair that is not yet compared
    int position;//uint that is currently looked at when trying to establish the length of an escape segment

    int localCounter;//used to compare to localCounterMax, counts length of longest escape segment in base pairs (for each thread relevant)
    int localCounterMax;

    //construct shifted version of Read & Ref uint when needed down the line
    uint ReadTmp;
    uint RefTmp;
    uint ReadTmpHelp;//when shift occurs denotes the uint that is shifted in
    uint xorComparison;//comparison between (shifted) read and reference

    //workload of SNR graph is distributed among different threads. All together they cover -ErrThreshold ... ErrThreshold
    int rowStart = -ErrThreshold + (2*ErrThreshold+1)*threadIdx.x/blockDim.x; 
    int rowEnd = -ErrThreshold + (2*ErrThreshold+1)*(threadIdx.x+1)/blockDim.x; 
#if PRINT
	printf("DEBUG %d,%d: thread %d in block %d will run rows %d to %d (excluded) to find longest escape segment\n", threadIdx.x, blockIdx.x, threadIdx.x, blockIdx.x, rowStart, rowEnd);
#endif

    while (start + checkpoint/bpInUint < end){//in each iteration one checkpoint is established 
#if PRINT
	printf("DEBUG %d,%d: checkpoint is at basepair index %d \n", threadIdx.x, blockIdx.x, checkpoint);
#endif
	localCounterMax = 0;
        //each thread should go over several rows in the SNR Graph, here we go over consecutive rows for a given thread. Rows go from -ErrorThreshold to ErrorThreshold
        for (int row = rowStart; row < rowEnd; row++)
        {//a positive row means read is right shifted in comparison to ref and a negative row means read is left shifted in comparison to ref
            localCounter = 0;//for each row the length of the escape segment should be computed, thus the counter has to be resetted for new row
            position = checkpoint/bpInUint;//start at checkpoint
            while (true)//calculates length of escape segment by going through uints, breaks at mismatch
            {
                //if read does not quite fit into multiples of uints that is not an issue since it will be completed on both sides with 0's that will yield a perfect match. However, we must quit the loop if we are through
//#if PRINT > 1
//	printf("DEBUG %d,%d: position = %d", threadIdx.x, blockIdx.x, position);
//#endif
                if (start + position == end)
			break;
                RefTmp = Dev_RefSeq[start + position];
		int readPos = start + position - row/bpInUint;
		if (readPos < start || readPos >= end)
			ReadTmp = 0xffffffff;
		else
                	ReadTmp = Dev_ReadSeq[readPos];
		//off diagonal ReadTmp may have non integer shift and thus need correction
                if (row > 0){//net insertions/shift right or main row
                    if (readPos-1 < start)//outside bounds, thus 1111 will be used to not have an accidental match
                        ReadTmpHelp = 0xffffffff;
                    else
                        ReadTmpHelp = Dev_ReadSeq[readPos - 1];
                    ReadTmp = ReadTmp >> bpBits * (row % bpInUint);
                    ReadTmp = ReadTmp | (ReadTmpHelp <<  bpBits * (bpInUint - row % bpInUint));
                }
                else if (row < 0){//net deletions/shift left
                    if (readPos + 1 >= end)//outside bounds, thus 1111 will be used to not have an accidental match
                        ReadTmpHelp = 0xffffffff;
                    else
                        ReadTmpHelp = Dev_ReadSeq[readPos + 1];
                    ReadTmp = ReadTmp << bpBits * (-row % bpInUint);
                    ReadTmp = ReadTmp | (ReadTmpHelp >> bpBits * (bpInUint - (-row) % bpInUint));
                }
                xorComparison = ReadTmp ^ RefTmp;
#if SNR //saving into SNR graph for later printing
		singNetRout[blockIdx.x * Number_of_Uints_inside_each_read * (2*ErrThreshold+1) + Number_of_Uints_inside_each_read * (row+ErrThreshold) + position] = xorComparison;
#endif
       	        if (position == checkpoint/bpInUint){//first iteration looking at the first uint after a new checkpoint we need to shift out the first few bits that we already considered up to the checkpoint
		    int shift = (checkpoint % bpInUint)*bpBits;
		    xorComparison = xorComparison << shift; 
		    if (shift > 0){
			SetBit(xorComparison, shift-1);//must introduce a 1 to mark boundary of shifted uint
		    }
	        }

//#if PRINT > 1
//		printf(UINT_TO_BINARY_PATTERN, UINT_TO_BINARY(xorComparison));
//#endif
	        int increment;
	        if (xorComparison == 0){//__clz does not count full zero uints
		    increment = bpInUint;
	        }
	        else{
		    increment = __clz(xorComparison)/bpBits;
	        }
	        localCounter += increment;
	        if (increment != 0 && (checkpoint + localCounter) % bpInUint == 0){//equal to all 0's, however the shifted 1 (used above to keep a proper count) prevents all 0's => treated specially
		    position += 1;
	        }
	        else{
		    break;//checkpoint reached, seize further computation to prevent calculating whole SNR Graph
	        }
            }//end while(true)
#if PRINT > 1
	printf("DEBUG %d,%d: row %d finished with the escape segment length of %d (max so far %d) \n", threadIdx.x, blockIdx.x, row, localCounter, localCounterMax);
#endif
            if (localCounter > localCounterMax)//update maximum length of escape segment
                    localCounterMax = localCounter;
        }//end for (int row = -ErrorThreshold + (2*ErrorThreshold+1)/blockDim.x*threadId.x; row < -ErrorThreshold + (2*ErrorThreshold+1)/blockDim.x*(threadId.x+1))
#if PRINT
        printf("DEBUG %d,%d: the length of the longest escape segment is given by %d \n", threadIdx.x, blockIdx.x, localCounterMax);
#endif
        atomicMax(&escapeLength[blockIdx.x], localCounterMax); //maximum escape segment is established
        __syncthreads();//only when all threads are finished with their rows can the next checkpoint be established for all threads
        checkpoint += escapeLength[blockIdx.x] + 1; //+1 since the element in the vertical routing track does not need to match
	if (start + checkpoint/bpInUint < end)
        	AccumulatedErrs += 1;
        __syncthreads();//waits for all threads to load the new checkpoint (would be terrible if escapeLength was resetted before that)
        if (threadIdx.x == 0)
            atomicExch(&escapeLength[blockIdx.x], 0);//resetting escapeLength to 0
        __syncthreads();
#if PRINT
	printf("DEBUG %d,%d: Accumulated Errors so far: %d \n", threadIdx.x, blockIdx.x, AccumulatedErrs);	
#endif
        if (AccumulatedErrs > ErrThreshold){
#if PRINT
        printf("DEBUG %d,%d: the accumulated errors surpassed the error threshold with value %d \n", threadIdx.x, blockIdx.x, AccumulatedErrs);
#endif
            break;//early shutdown of block since read failed filter
        }
    }//end while (start + checkpoint/bpInUint < end)//in each iteration one checkpoint is established 


    if (threadIdx.x == 0)
        Dev_Results[blockIdx.x] = AccumulatedErrs;

#if PRINT
    	printf("DEBUG %d,%d: execution of kernel with thread %d in block %d has terminated \n", threadIdx.x, blockIdx.x, threadIdx.x, blockIdx.x);
#endif
}

//this implementation uses 4 bits to encode a single character => allows for more information than just ACTG, for example N (unknown base pair)
//ReadLength measures the length of the read in basepairs
void readSequences(uint * ReadSeq, uint * RefSeq, int NumReads, int ReadLength, const char * const filename){
    FILE * fp;
    char * line = NULL;
    size_t len = 0;
    char *p; //when reading each char_basepair from the file, we read it into p.
    
    //try to open file
    fp = fopen(filename, "r");
    if (!fp){
        printf("Sorry, the file does not exist or you do not have access permission\n");
        exit(-1);
    }

    for(int this_read = 0; this_read < NumReads; this_read++){//iterate over all reads/lines of the file
             getline(&line, &len, fp);//read the line and store it in the line variable with the buffer length in the len variable
             int read_offset = this_read * (ReadLength/bpInUint + (ReadLength % bpInUint != 0));//offset measured in uint due to which read is examined right now, 1 uint = 32 bit, 1 bp = 4 bit => 8 bp in 1 uint
 
             //encoded as: AC ... = 0000 0010 within one uint. Basically BigEndian on word/array level. Thus the second uint stores bases 9-16
             //This encoding allows the use of clz operation
             p = strtok(line, "\t");//breaks line using the delimiter "\t", returns pointer to first element (read)
             for (int j = 0; j < ReadLength; j++){
                 switch(p[j]){
                     case 'A':
                         break;//do nothing (this is like storing 0000)
                     case 'C'://should actually just advance by 4 bits, but since array notation jumps by 32 bits we should jump in every 32/4 = 8th iteration one further
                         SetBit(ReadSeq[j/bpInUint + read_offset], (bpInUint - 1 - j%bpInUint) * bpBits + 1); //sets second bit... 0010 of jth basepair inside uint
                         break;//                                               offset in basepairs within current uint + second bit
                     case 'G':
                         SetBit(ReadSeq[j/bpInUint + read_offset], (bpInUint - 1 - j%bpInUint) * bpBits); //sets first bit... 0001
                         break;
                     case 'T':
                         SetBit(ReadSeq[j/bpInUint + read_offset], (bpInUint - 1 - j%bpInUint) * bpBits); //sets second and first bit... 0011
                         SetBit(ReadSeq[j/bpInUint + read_offset], (bpInUint - 1 - j%bpInUint) * bpBits + 1);
                 }
             }
	     //fill with 1's to count it as an error when comparing a base (ACTG) against nothing
	     for (int j = ReadLength; (ReadLength/bpInUint + (ReadLength % bpInUint != 0)) * bpInUint; j++){
		     ReadSeq[j/bpInUint + read_offset] |= (0x0F << ((bpInUint - 1 - j%bpInUint) * bpBits));
	     }
             p = strtok(NULL, "\t");//advances to the next string in the broken line, in this case the reference
             for (int j = 0; j < ReadLength; j++){
                 switch(p[j]){
                     case 'A':
                         break;//do nothing (this is like storing 0000)
                     case 'C':
                         SetBit(RefSeq[j/bpInUint + read_offset], (bpInUint - 1 - j%bpInUint) * bpBits + 1);
                         break;
                     case 'G':
                         SetBit(RefSeq[j/bpInUint + read_offset], (bpInUint - 1 - j%bpInUint) * bpBits);
                         break;
                     case 'T':
                         SetBit(RefSeq[j/bpInUint + read_offset], (bpInUint - 1 - j%bpInUint) * bpBits);
                         SetBit(RefSeq[j/bpInUint + read_offset], (bpInUint - 1 - j%bpInUint) * bpBits + 1);
                 }
             }
	     for (int j = ReadLength; j < (ReadLength/bpInUint + (ReadLength % bpInUint != 0)) * bpInUint; j++){
		     RefSeq[j/bpInUint + read_offset] |= (0x0F << ((bpInUint - 1 - j%bpInUint) * bpBits));
	     }
     }
     fclose(fp);

}

//used when setting up cuda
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
   if (argc != 6){
        printf("Incorrect arguments..\n./Snake-on-GPU-long-read-shared-memory [ReadLength] [ReadandRefFile] [#reads] [ErrorThreshld] [ThreadsPerRead]\n");
        exit(-1);
    }
 
    int ReadLength = atoi(argv[1]);//Length of reads measured in base pairs, at the same time this is also the length of a potential reference sequences that could match
    int NumReads = atoi(argv[3]); // Number of read/ref combinations
    const char * const filename = argv[2]; //filename of file with read and ref combinations
    int ErrorThreshold = atoi(argv[4]);
    int Concurrent_threads_In_Read = atoi(argv[5]);
    //should be a multiple of 32 if each thread does exactly the same thing => all warps are always full
    //the SNR problem is subdivided into Concurrent_threads_In_Read many blocks stacked on top of one another. Thus only 1/Concurrent_threads_In_Read many escape segments must be calculated by each read which is then combined after the longest is established for each part. Therefore there is no need to partition the read into chunks since plenty of threads will be concurrently active.

    //get number of CUDA devices (GPUs)
    int device_count;
    cudaCheckError(cudaGetDeviceCount(&device_count), "Couldn't get device count!");
    if (device_count == 0){
        fprintf(stderr, "gpuDeviceInit() CUDA error: no devices supporting CUDA.\n");
        exit(EXIT_FAILURE);
    }
    
    //select one GPU (with id = 0) to run kernel on
    int devID = 0;
    cudaCheckError(cudaSetDevice(devID), "Couldn't set device!");

    //print selected device with its properties
    cudaDeviceProp deviceProps; //struct with properties of CUDA device
    cudaCheckError(cudaGetDeviceProperties(&deviceProps, devID), "Couldn't get Device Properties");
    printf("GPU Device %d: \"%s\" with compute capability %d.%d\n\n", devID, deviceProps.name, deviceProps.major, deviceProps.minor);
    
    //memory allocation inside the host
    size_t Number_of_Uints_inside_each_read = ReadLength/bpInUint + (ReadLength % bpInUint != 0); //ceiling operation to count number of 32 bit blocks that must be used to store a read/reference
    uint* ReadSeq = (uint*) calloc(NumReads * Number_of_Uints_inside_each_read, sizeof(uint));//32 bit per uint, using a 4 bit encoding we thus have 8 base pairs per pointer
    uint* RefSeq = (uint*) calloc(NumReads * Number_of_Uints_inside_each_read, sizeof(uint));
    uint* Results = (uint*) calloc(NumReads, sizeof(uint)); //lower bound for each read/ref combination, combination will be discarded if it is over threshold, initialized to 0 (calloc)

    //read from file into host both the sequences and the references
    readSequences(ReadSeq, RefSeq, NumReads, ReadLength, filename);
#if PRINT
    printf("read/ref have been successfully read, printing first read/ref \n");
    for (int i = 0; i < Number_of_Uints_inside_each_read; i++){
    	printf(UINT_TO_ACGT_PATTERN, UINT_TO_ACGT(ReadSeq[i]));
	printf("\n");
    }
    for (int i = 0; i < Number_of_Uints_inside_each_read; i++){
    	printf(UINT_TO_ACGT_PATTERN, UINT_TO_ACGT(RefSeq[i]));
	printf("\n");
    }
#endif

    //memory allocation inside the device/GPU
    uint* Dev_ReadSeq;
    uint* Dev_RefSeq;
    uint* Dev_Results;//Result from comparison, is then copied back
    cudaMalloc((uint**)&Dev_ReadSeq, NumReads * Number_of_Uints_inside_each_read * sizeof(uint)); //second argument measures in bytes, thus multiplied by sizeof(uint)
    cudaMalloc((uint**)&Dev_RefSeq, NumReads * Number_of_Uints_inside_each_read * sizeof(uint)); //allocates just as much memory as on the host
    cudaMalloc((uint**)&Dev_Results, NumReads * sizeof(uint)); //for each read/ref combination we return the lower error bound

    //option (SNR = 1) to save and later print the constructed SNR graph for each block
    uint* singNetRout;
#if SNR
    cudaMalloc((uint**)&singNetRout, NumReads * Number_of_Uints_inside_each_read*(2*ErrorThreshold+1) * sizeof(uint));
    cudaMemset(singNetRout, 0xCC, NumReads * Number_of_Uints_inside_each_read*(2*ErrorThreshold+1) * sizeof(uint)); //Initializes SNR to repeated 1100's to indicate with which part was not calculated, note thst this combination cannot be achieved by xor of ACTG

#endif 

    //used to record the ellapsed time for memory copy
    cudaEvent_t start_mem1, stop_mem1;
    cudaEventCreate(&start_mem1);
    cudaEventCreate(&stop_mem1);

    cudaEventRecord(start_mem1);//"start clock"
    
    //copy reads and reference to device memory (DRAM), then when it is used by kernel it is copied to a SMM (cache or register), also initializes result to 0
    cudaMemcpyAsync(Dev_ReadSeq, ReadSeq, NumReads * Number_of_Uints_inside_each_read * sizeof(uint), cudaMemcpyHostToDevice);
    cudaMemcpyAsync(Dev_RefSeq, RefSeq, NumReads * Number_of_Uints_inside_each_read * sizeof(uint), cudaMemcpyHostToDevice);
    cudaMemcpyAsync(Dev_Results, Results, NumReads * sizeof(uint), cudaMemcpyHostToDevice); //initializes to 0
    
    cudaDeviceSynchronize();

    free(ReadSeq);
    free(RefSeq);//no longer needed since memory read/reference data is already copied to gpu
   
    //calculate the ellapsed time
    cudaEventRecord(stop_mem1);//"end clock"
    cudaEventSynchronize(stop_mem1);
    float milliseconds_memory_copy1 = 0;
    cudaEventElapsedTime(&milliseconds_memory_copy1, start_mem1, stop_mem1);


    //used to record the ellapsed time for kernel execution
    cudaEvent_t start_kern, stop_kern;
    cudaEventCreate(&start_kern);
    cudaEventCreate(&stop_kern);

    cudaEventRecord(start_kern);//"start clock"

    //call gpu kernel to verify read/ref sequences, each block gets shared memory assigned, once for the read and once for the reference, also allocate space for shared escapeLength (used for synchronization)
    SneakySnake<<<NumReads, Concurrent_threads_In_Read, 2 * Number_of_Uints_inside_each_read * sizeof(uint) + sizeof(uint)>>>(Dev_ReadSeq, Dev_RefSeq, Number_of_Uints_inside_each_read, Dev_Results, singNetRout, ErrorThreshold);

    //calculate the ellapsed time
    cudaEventRecord(stop_kern);//"end clock"
    cudaEventSynchronize(stop_kern);
    float milliseconds_kernel = 0;
    cudaEventElapsedTime(&milliseconds_kernel, start_kern, stop_kern);




    //used to record the ellapsed time for memory copy
    cudaEvent_t start_mem2, stop_mem2;
    cudaEventCreate(&start_mem2);
    cudaEventCreate(&stop_mem2);

    cudaEventRecord(start_mem2);//"start clock"

    cudaMemcpy(Results, Dev_Results, NumReads * sizeof(uint), cudaMemcpyDeviceToHost);//also waits for kernel to finish ~ cudaDeviceSynchronize
    //free(escapeLength); //somehow does not work, might have to look into that, however this is not vital to performance
    cudaFree(Dev_ReadSeq);//no longer needed since calculation is done
    cudaFree(Dev_RefSeq);
    cudaFree(Dev_Results);
   

    //calculate the ellapsed time
    cudaEventRecord(stop_mem2);//"end clock"
    cudaEventSynchronize(stop_mem2);
    float milliseconds_memory_copy2 = 0;
    cudaEventElapsedTime(&milliseconds_memory_copy1, start_mem2, stop_mem2);

    //writes the SNR Graph to a file if SNR = 1
#if SNR //does it also work if the ErrThreshold is surpassed? Just zeros after that... SEGMENTATION FAULT PROBABLY OCCURS SOMEWHERE HERE!!!
    uint* singNetRoutHost = (uint*) calloc(NumReads * Number_of_Uints_inside_each_read*(2*ErrorThreshold+1), sizeof(uint));
    cudaMemcpy(singNetRoutHost, singNetRout, NumReads * Number_of_Uints_inside_each_read*(2*ErrorThreshold+1) * sizeof(uint), cudaMemcpyDeviceToHost);//also waits for kernel to finish ~ cudaDeviceSynchronize
    cudaFree(singNetRout);
    printf("store SNR Graph\n");
    FILE *fSNR = fopen("SNR_Graph", "wb");
    for (int block = 0; block < NumReads; block++){
    	fprintf(fSNR, "SNR Graph of block %d \n", block);
    	for (int r = 0; r < 2*ErrorThreshold + 1; r++){ 
    	    fprintf(fSNR, "row %d: ", r - ErrorThreshold);
	    for (int pos = 0; pos < Number_of_Uints_inside_each_read; pos++){
		fprintf(fSNR, UINT_TO_BINARY_PATTERN, UINT_TO_BINARY(singNetRoutHost[block * Number_of_Uints_inside_each_read * (2*ErrorThreshold+1) + Number_of_Uints_inside_each_read * r + pos]));
		fputc('-', fSNR);
	    }
    	    fputc('\n', fSNR); 
    	}
    	fputc('\n',fSNR);
    }
    fclose(fSNR);
    free(singNetRoutHost);
#endif


    //use threshold to determine the number of accepted reads
    int accepted = 0;
    for(int i = 0; i < NumReads; i++){
	printf("Results[%d] = %d \n", i, Results[i]);
        if(Results[i] <= ErrorThreshold)
          accepted += 1;
    }
    free(Results);

    float milliseconds_memory_copy = milliseconds_memory_copy1 + milliseconds_memory_copy2;
    printf("E: \t %d \t memory copy: \t %5.4f \t kernel: \t %5.4f \t Accepted: \t %10d \t Rejected: \t %10d\n", ErrorThreshold, milliseconds_memory_copy, milliseconds_kernel, accepted, NumReads - accepted);
    return 0;
}
