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
  Tobias Senti
      tsenti@student.ethz.ch
  Date:
  February 18th, 2021

  This is the final variant that should be used for shorter reads.
  Each KMER gets calculated by its own threadblock. KMERs only stop calculating if their local error counter exceeds the errorThreshold.
  This means if the first KMER exceeds the errorThreshold, then it exits early, but the other KMERs have no way of knowing that and keep on calculating.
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

//#define warp_size 32 //how many warps per streaming multiprocessor
//#define SharedPartDevice 64
//#define NBytes 8 //number of bytes of shared memory that each thread gets access to (32 bits = 8 bytes)
#define PRINT 0 //print 0 will disable print, print 1 enable it, print 2 allows information about individual rows to be leaked and print
#define SNR 0 //SNR 0 will disable the storage of a SNR graph to a file, 1 will enable it
#define PRINT_READREF_FILE 0 //0 disables it, if this is 1 the input file gets printed to the console
#define SNR_HEX 0 //0 disables it, if this is 1 the output graph gets printed as HEX values, usefull for debugging
#define EARLY_EXIT 1 //If 1, the algorithm stops calculating if the amount of edits is larger than the error threshold

#define CHECK_FOR_LONGER_REFERENCE 1 //If this is 1, then an error is thrown if the reference is longer than the read
#define KMER_SCHEDULE_DEBUG 0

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

#if bpBits == 4
    #define BP_TO_BINARY_PATTERN "%c%c%c%c%c%c%c%c"
    #define BP_TO_BINARY(uint)  \
	(uint & 0xC0000000 ? '-' : (uint & 0xF0000000 ? '1' : '0')), \
	(uint & 0x0C000000 ? '-' : (uint & 0x0F000000 ? '1' : '0')), \
	(uint & 0x00C00000 ? '-' : (uint & 0x00F00000 ? '1' : '0')), \
	(uint & 0x000C0000 ? '-' : (uint & 0x000F0000 ? '1' : '0')), \
	(uint & 0x0000C000 ? '-' : (uint & 0x0000F000 ? '1' : '0')), \
	(uint & 0x00000C00 ? '-' : (uint & 0x00000F00 ? '1' : '0')), \
	(uint & 0x000000C0 ? '-' : (uint & 0x000000F0 ? '1' : '0')), \
	(uint & 0x0000000C ? '-' : (uint & 0x0000000F ? '1' : '0')) 

    #define UINT_TO_ACGT_PATTERN "%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c"
    #define UINT_TO_ACGT(uint)  \
    ((uint & 0xF0000000) == 0x00000000 ? 'A' : 0), \
    ((uint & 0xF0000000) == 0x20000000 ? 'C' : 0), \
    ((uint & 0xF0000000) == 0x10000000 ? 'G' : 0), \
    ((uint & 0xF0000000) == 0x30000000 ? 'T' : 0), \
    ((uint & 0xF0000000) >  0x30000000 ? 'N' : 0), \
    ((uint & 0x0F000000) == 0x00000000 ? 'A' : 0), \
    ((uint & 0x0F000000) == 0x02000000 ? 'C' : 0), \
    ((uint & 0x0F000000) == 0x01000000 ? 'G' : 0), \
    ((uint & 0x0F000000) == 0x03000000 ? 'T' : 0), \
    ((uint & 0x0F000000) >  0x03000000 ? 'N' : 0), \
    ((uint & 0x00F00000) == 0x00000000 ? 'A' : 0), \
    ((uint & 0x00F00000) == 0x00200000 ? 'C' : 0), \
    ((uint & 0x00F00000) == 0x00100000 ? 'G' : 0), \
    ((uint & 0x00F00000) == 0x00300000 ? 'T' : 0), \
    ((uint & 0x00F00000) >  0x00300000 ? 'N' : 0), \
    ((uint & 0x000F0000) == 0x00000000 ? 'A' : 0), \
    ((uint & 0x000F0000) == 0x00020000 ? 'C' : 0), \
    ((uint & 0x000F0000) == 0x00010000 ? 'G' : 0), \
    ((uint & 0x000F0000) == 0x00030000 ? 'T' : 0), \
    ((uint & 0x000F0000) >  0x00030000 ? 'N' : 0), \
    ((uint & 0x0000F000) == 0x00000000 ? 'A' : 0), \
    ((uint & 0x0000F000) == 0x00002000 ? 'C' : 0), \
    ((uint & 0x0000F000) == 0x00001000 ? 'G' : 0), \
    ((uint & 0x0000F000) == 0x00003000 ? 'T' : 0), \
    ((uint & 0x0000F000) >  0x00003000 ? 'N' : 0), \
    ((uint & 0x00000F00) == 0x00000000 ? 'A' : 0), \
    ((uint & 0x00000F00) == 0x00000200 ? 'C' : 0), \
    ((uint & 0x00000F00) == 0x00000100 ? 'G' : 0), \
    ((uint & 0x00000F00) == 0x00000300 ? 'T' : 0), \
    ((uint & 0x00000F00) >  0x00000300 ? 'N' : 0), \
    ((uint & 0x000000F0) == 0x00000000 ? 'A' : 0), \
    ((uint & 0x000000F0) == 0x00000020 ? 'C' : 0), \
    ((uint & 0x000000F0) == 0x00000010 ? 'G' : 0), \
    ((uint & 0x000000F0) == 0x00000030 ? 'T' : 0), \
    ((uint & 0x000000F0) >  0x00000030 ? 'N' : 0), \
    ((uint & 0x0000000F) == 0x00000000 ? 'A' : 0), \
    ((uint & 0x0000000F) == 0x00000002 ? 'C' : 0), \
    ((uint & 0x0000000F) == 0x00000001 ? 'G' : 0), \
    ((uint & 0x0000000F) == 0x00000003 ? 'T' : 0), \
    ((uint & 0x0000000F) >  0x00000003 ? 'N' : 0)
#elif bpBits == 2
    #define BP_TO_BINARY_PATTERN "%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c"
    #define BP_TO_BINARY(uint) \
    (uint & 0xC0000000 ? '1' : '0'), \
    (uint & 0x30000000 ? '1' : '0'), \
    (uint & 0x0C000000 ? '1' : '0'), \
    (uint & 0x03000000 ? '1' : '0'), \
    (uint & 0x00C00000 ? '1' : '0'), \
    (uint & 0x00300000 ? '1' : '0'), \
    (uint & 0x000C0000 ? '1' : '0'), \
    (uint & 0x00030000 ? '1' : '0'), \
    (uint & 0x0000C000 ? '1' : '0'), \
    (uint & 0x00003000 ? '1' : '0'), \
    (uint & 0x00000C00 ? '1' : '0'), \
    (uint & 0x00000300 ? '1' : '0'), \
    (uint & 0x000000C0 ? '1' : '0'), \
    (uint & 0x00000030 ? '1' : '0'), \
    (uint & 0x0000000C ? '1' : '0'), \
    (uint & 0x00000003 ? '1' : '0')

    #define UINT_TO_ACGT_PATTERN "%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c%c"
    #define UINT_TO_ACGT(uint)  \
    ((uint & 0xC0000000) == 0x00000000 ? 'A' : 0), \
    ((uint & 0xC0000000) == 0x40000000 ? 'G' : 0), \
    ((uint & 0xC0000000) == 0x80000000 ? 'C' : 0), \
    ((uint & 0xC0000000) == 0xC0000000 ? 'T' : 0), \
    ((uint & 0x30000000) == 0x00000000 ? 'A' : 0), \
    ((uint & 0x30000000) == 0x10000000 ? 'G' : 0), \
    ((uint & 0x30000000) == 0x20000000 ? 'C' : 0), \
    ((uint & 0x30000000) == 0x30000000 ? 'T' : 0), \
    ((uint & 0x0C000000) == 0x00000000 ? 'A' : 0), \
    ((uint & 0x0C000000) == 0x04000000 ? 'G' : 0), \
    ((uint & 0x0C000000) == 0x08000000 ? 'C' : 0), \
    ((uint & 0x0C000000) == 0x0C000000 ? 'T' : 0), \
    ((uint & 0x03000000) == 0x00000000 ? 'A' : 0), \
    ((uint & 0x03000000) == 0x01000000 ? 'G' : 0), \
    ((uint & 0x03000000) == 0x02000000 ? 'C' : 0), \
    ((uint & 0x03000000) == 0x03000000 ? 'T' : 0), \
    ((uint & 0x00C00000) == 0x00000000 ? 'A' : 0), \
    ((uint & 0x00C00000) == 0x00400000 ? 'G' : 0), \
    ((uint & 0x00C00000) == 0x00800000 ? 'C' : 0), \
    ((uint & 0x00C00000) == 0x00C00000 ? 'T' : 0), \
    ((uint & 0x00300000) == 0x00000000 ? 'A' : 0), \
    ((uint & 0x00300000) == 0x00100000 ? 'G' : 0), \
    ((uint & 0x00300000) == 0x00200000 ? 'C' : 0), \
    ((uint & 0x00300000) == 0x00300000 ? 'T' : 0), \
    ((uint & 0x000C0000) == 0x00000000 ? 'A' : 0), \
    ((uint & 0x000C0000) == 0x00040000 ? 'G' : 0), \
    ((uint & 0x000C0000) == 0x00080000 ? 'C' : 0), \
    ((uint & 0x000C0000) == 0x000C0000 ? 'T' : 0), \
    ((uint & 0x00030000) == 0x00000000 ? 'A' : 0), \
    ((uint & 0x00030000) == 0x00010000 ? 'G' : 0), \
    ((uint & 0x00030000) == 0x00020000 ? 'C' : 0), \
    ((uint & 0x00030000) == 0x00030000 ? 'T' : 0), \
    ((uint & 0x0000C000) == 0x00000000 ? 'A' : 0), \
    ((uint & 0x0000C000) == 0x00004000 ? 'G' : 0), \
    ((uint & 0x0000C000) == 0x00008000 ? 'C' : 0), \
    ((uint & 0x0000C000) == 0x0000C000 ? 'T' : 0), \
    ((uint & 0x00003000) == 0x00000000 ? 'A' : 0), \
    ((uint & 0x00003000) == 0x00001000 ? 'G' : 0), \
    ((uint & 0x00003000) == 0x00002000 ? 'C' : 0), \
    ((uint & 0x00003000) == 0x00003000 ? 'T' : 0), \
    ((uint & 0x00000C00) == 0x00000000 ? 'A' : 0), \
    ((uint & 0x00000C00) == 0x00000400 ? 'G' : 0), \
    ((uint & 0x00000C00) == 0x00000800 ? 'C' : 0), \
    ((uint & 0x00000C00) == 0x00000C00 ? 'T' : 0), \
    ((uint & 0x00000300) == 0x00000000 ? 'A' : 0), \
    ((uint & 0x00000300) == 0x00000100 ? 'G' : 0), \
    ((uint & 0x00000300) == 0x00000200 ? 'C' : 0), \
    ((uint & 0x00000300) == 0x00000300 ? 'T' : 0), \
    ((uint & 0x000000C0) == 0x00000000 ? 'A' : 0), \
    ((uint & 0x000000C0) == 0x00000040 ? 'G' : 0), \
    ((uint & 0x000000C0) == 0x00000080 ? 'C' : 0), \
    ((uint & 0x000000C0) == 0x000000C0 ? 'T' : 0), \
    ((uint & 0x00000030) == 0x00000000 ? 'A' : 0), \
    ((uint & 0x00000030) == 0x00000010 ? 'G' : 0), \
    ((uint & 0x00000030) == 0x00000020 ? 'C' : 0), \
    ((uint & 0x00000030) == 0x00000030 ? 'T' : 0), \
    ((uint & 0x0000000C) == 0x00000000 ? 'A' : 0), \
    ((uint & 0x0000000C) == 0x00000004 ? 'G' : 0), \
    ((uint & 0x0000000C) == 0x00000008 ? 'C' : 0), \
    ((uint & 0x0000000C) == 0x0000000C ? 'T' : 0), \
    ((uint & 0x00000003) == 0x00000000 ? 'A' : 0), \
    ((uint & 0x00000003) == 0x00000001 ? 'G' : 0), \
    ((uint & 0x00000003) == 0x00000002 ? 'C' : 0), \
    ((uint & 0x00000003) == 0x00000003 ? 'T' : 0)
#endif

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

//The pointers Dev_Read, Dev_Ref hold the data where all reads (NumReads) are stored in respectively KmerLength_in_Uints uint blocks, the corresponding results
//will be stored in the memory location of Dev_Results with each read having one uint to store the errors. Atomic operations to these elements are needed in case several threads work on the same
//read since they share the same error counter. EscapeLength denotes a single int that is shared between all threads to get maximum escape segment length => determines next checkpoint
//singNetRout will only be allocated if SNR = 1 and is used to store the single net routing graph constructed by the algorithm
__global__ void SneakySnake(uint* Dev_Read, uint* Dev_Ref, uint* ReadUintOffsets, uint* ReadLengthsBP, uint* Dev_Results, uint* singNetRout, int ErrThreshold, uint kMerInPercent, uint NumReads, int singleRead)
{
#if PRINT
    printf("DEBUG %d,%d: running kernel with thread %d/%d in block %d/%d \n", threadIdx.x, blockIdx.x, threadIdx.x, blockDim.x, blockIdx.x, gridDim.x);
#endif

    int readIndex = blockIdx.x % NumReads; //The read this block is responsible for
    int kmerIndex = blockIdx.x / NumReads; //The kmer inside the read this block processes


    int KmerLengthBPs = ReadLengthsBP[(singleRead == 0) ? readIndex : 0] * kMerInPercent / 100; //Length in bps of this kmer
    KmerLengthBPs -= KmerLengthBPs % bpBits; //Must be divisible by 8

    int KmerLengthUints = KmerLengthBPs / bpBits; //The length of this kmer in uints

    int AccumulatedErrs = 0;//errors over whole read, set by all threads to avoid another synchronization and used to detect early finish of function

    int original_read_start = ReadUintOffsets[readIndex]; //Where the original read starts
    int original_read_end =  ReadUintOffsets[readIndex + 1];
    int original_Read_Length_In_Uints = original_read_end - original_read_start; //Where the original read ends

    int start = original_read_start + KmerLengthUints * kmerIndex;///where the kmer starts
    int readStart = KmerLengthUints * kmerIndex;
    int end = start + KmerLengthUints; //where the next kmer will start (just after this kmer ends)

    if(original_read_end - end < KmerLengthUints) { //If the next kmer is smaller than a whole kmer, add it to this one
        end = original_read_end;
        KmerLengthBPs = ReadLengthsBP[(singleRead == 0) ? readIndex : 0] - bpBits * KmerLengthUints * kmerIndex;
    }

#if PRINT
	printf("DEBUG %d,%d: read/ref go from %d to %d \n", threadIdx.x, blockIdx.x, start, end);
#endif

    int checkpoint = 0;//location of last checkpoint given in base pairs (within given read). Always set to base pair that is not yet compared
    int position;//uint that is currently looked at when trying to establish the length of an escape segment

    int localCounter;//used to compare to localCounterMax, counts length of longest escape segment in base pairs (for each thread relevant)
    int localCounterMax;

    uint xorComparison;//comparison between (shifted) read and reference

    //workload of SNR graph is distributed among different threads. All together they cover -ErrThreshold ... ErrThreshold
    int rowStart = -ErrThreshold + (2*ErrThreshold+1)*threadIdx.x/blockDim.x;
    int rowEnd = -ErrThreshold + (2*ErrThreshold+1)*(threadIdx.x+1)/blockDim.x;
#if PRINT
	printf("DEBUG %d,%d: thread %d in block %d will run rows %d to %d (excluded) to find longest escape segment\n", threadIdx.x, blockIdx.x, threadIdx.x, blockIdx.x, rowStart, rowEnd);
#endif

    __shared__ uint escapeLength;

    escapeLength = 0;

    while (start + checkpoint/bpInUint < end) {//in each iteration one checkpoint is established 
#if PRINT
        printf("DEBUG %d,%d: checkpoint is at basepair index %d \n", threadIdx.x, blockIdx.x, checkpoint);
#endif
	    localCounterMax = 0;
        //each thread should go over several rows in the SNR Graph, here we go over consecutive rows for a given thread. Rows go from -ErrorThreshold to ErrorThreshold
        for (int row = rowStart; row < rowEnd; row++)
        {//a positive row means read is right shifted in comparison to ref and a negative row means read is left shifted in comparison to ref
            int absRow = row;
            if (absRow < 0)
	            absRow *= -1;
            localCounter = 0;//for each row the length of the escape segment should be computed, thus the counter has to be resetted for new row
            position = checkpoint/bpInUint;//start at checkpoint
#if PRINT > 1
	        printf("position for row %d is %d, with checkpoint %d \n", row, position, checkpoint);
#endif
	        while (true)//calculates length of escape segment by going through uints, breaks at mismatch
            {
                //if read does not quite fit into multiples of uints that is not an issue since it will be completed on both sides with 0's that will yield a perfect match. However, we must quit the loop if we are through
                if (start + position == end)
			        break;

		        uint ReadTmp;
		        uint RefTmp;
		        uint ReadTmpHelp;

		        RefTmp = Dev_Ref[start + position];
                
                int ReadPos = start + position + row/bpInUint;
                int ReadReadPos = (singleRead == 0) ? ReadPos : readStart + position + row/bpInUint;
		        if (row > 0) {//net insertion/shift right
                    if (ReadPos >= original_read_start + original_Read_Length_In_Uints)
                        ReadTmp = 0xffffffff;
			        else
				        ReadTmp = Dev_Read[ReadReadPos];
			
                    if (ReadPos+1 >= original_read_start + original_Read_Length_In_Uints)
			            ReadTmpHelp = 0xffffffff;
			        else
			            ReadTmpHelp = Dev_Read[ReadReadPos + 1];

			        ReadTmp = ReadTmp << bpBits * (absRow % bpInUint);
			        ReadTmp = ReadTmp | (ReadTmpHelp >>  bpBits * (bpInUint - absRow % bpInUint));
		        } else {//deletion/shift left
			        if (ReadPos < original_read_start)
				        ReadTmp = 0xffffffff;
			        else
                        ReadTmp = Dev_Read[ReadReadPos];
			
			        if (ReadPos-1 < original_read_start)//outside bounds, thus 1111 will be used to not have an accidental match
			            ReadTmpHelp = 0xffffffff;
			        else
			            ReadTmpHelp = Dev_Read[ReadReadPos - 1];

			        ReadTmp = ReadTmp >> bpBits * (absRow % bpInUint);
			        ReadTmp = ReadTmp | (ReadTmpHelp <<  bpBits * (bpInUint - absRow % bpInUint));
		        }

		        xorComparison = ReadTmp ^ RefTmp;

#if SNR //saving into SNR graph for later printing
                uint snrStart = original_read_start * (2*ErrThreshold+1); //Where the snr of this read starts in memory

                uint row_index = original_Read_Length_In_Uints * (row+ErrThreshold); //Where the current row starts in memory

                uint columnOffsetInUints = KmerLengthUints * kmerIndex; //Where in the current row this kmerblock starts

                int position_index = columnOffsetInUints + position;

                uint snr_index = snrStart + row_index + position_index;

                if(position_index >= 0 && position_index < original_Read_Length_In_Uints) {
                    uint output = xorComparison;
                    if (start + position == end-1) {
                        output |= ((bpBits == 4) ? 0xCCCCCCCC : 0xFFFFFFFF) & (0xFFFFFFFF >> (32 - __ffs(output)));
                    }
                    
                    singNetRout[snr_index] = output;
                }
#endif

		        if (start + position == end-1) {//additional bits (outside read) are set to 0 (shouldn't be counted)
			        xorComparison = xorComparison & (0xFFFFFFFF << ((KmerLengthBPs % bpInUint)*bpBits));
		        }

		        if (position == checkpoint/bpInUint) {//first iteration looking at the first uint after a new checkpoint we need to shift out the first few bits that we already considered up to the checkpoint
                    int shift = (checkpoint % bpInUint)*bpBits;
                     xorComparison = xorComparison << shift;
                     if (shift > 0){
                         SetBit(xorComparison, shift-1);//must introduce a 1 to mark boundary of shifted uint
                     }
                 }
                 int increment;
                 if (xorComparison == 0) {//__clz does not count full zero uints
                     increment = bpInUint;
                 }
                 else {
                     increment = __clz(xorComparison)/bpBits;
                 }
                 localCounter += increment;
                 if (increment != 0 && (checkpoint + localCounter) % bpInUint == 0) {//equal to all 0's, however the shifted 1 (used above to keep a proper count) prevents all 0's => treated specially
                     position += 1;
                 }
                 else {
                     break;//checkpoint reached, seize further computation to prevent calculating whole SNR Graph
                 }

            }//end while(true)
#if PRINT > 1
	        printf("DEBUG %d,%d: row %d finished with the escape segment length of %d (max so far %d) \n", threadIdx.x, blockIdx.x, row, localCounter, localCounterMax);
#endif
            if (localCounter > localCounterMax)//update maximum length of escape segment
                localCounterMax = localCounter;
        }//end for
#if PRINT
        printf("DEBUG %d,%d: the length of the longest escape segment is given by %d \n", threadIdx.x, blockIdx.x, localCounterMax);
#endif
        atomicMax(&escapeLength, localCounterMax); //maximum escape segment is established
        __syncthreads();//only when all threads are finished with their rows can the next checkpoint be established for all threads
        checkpoint += escapeLength; 
	    if (start + checkpoint/bpInUint < end)
        	AccumulatedErrs += 1;
        checkpoint += 1; //+1 since the element in the vertical routing track does not need to match, but after we counted the error
        __syncthreads();//waits for all threads to load the new checkpoint (would be terrible if escapeLength was resetted before that)
        //if (threadIdx.x == 0)
            //atomicExch(&escapeLength, 0);//resetting escapeLength to 0
        escapeLength = 0;
        __syncthreads();
#if PRINT
        printf("DEBUG %d,%d: Accumulated Errors so far: %d \n", threadIdx.x, blockIdx.x, AccumulatedErrs);
        printf("%d %d\n", start + checkpoint/bpInUint, end);
#endif
        if (AccumulatedErrs > ErrThreshold) {
#if PRINT
            printf("DEBUG %d,%d: the accumulated errors surpassed the error threshold with value %d \n", threadIdx.x, blockIdx.x, AccumulatedErrs);
#endif
#if EARLY_EXIT
            break;//early shutdown of block since read failed filter
#endif
	    }
    }//end while -> in each iteration one checkpoint is established 
    if (threadIdx.x == 0)
        atomicAdd(&Dev_Results[readIndex], AccumulatedErrs);

#if PRINT
    printf("DEBUG %d,%d: execution of kernel with thread %d in block %d has terminated \n", threadIdx.x, blockIdx.x, threadIdx.x, blockIdx.x);
#endif
}

//Checks a give line for the correct format
//Returns true if an error is found
bool checkLine(char* line, int length, int KmerLengthBPs, int readCount) {
    if(strchr(line, '\t') == NULL) {
        printf("ERROR in read/ref-Pair %d: Tab not found! Read and Reference must be seperated by tab\n", readCount);
        return true;
    }

    for(int i = 0; i < KmerLengthBPs; i++) {
#if bpBits == 4
        if(line[i] != 'A' && line[i] != 'C' && line[i] != 'T' && line[i] != 'G' && line[i] != 'N') {
            printf("ERROR in read/ref-Pair %d: Character %d is not A,C,T,G or N\n", readCount, i + 1);
            return true;
        }
#else
        if(line[i] != 'A' && line[i] != 'C' && line[i] != 'T' && line[i] != 'G') {
            printf("ERROR in read/ref-Pair %d: Character %d is not A,C,T or G\n", readCount, i + 1);
            return true;
        }
#endif
    }

    char* ptr = strchr(line, '\t');
    for(int i = 1; ptr[i] != '\n'; i++) {
#if bpBits == 4
        if(i > KmerLengthBPs) {
            if (CHECK_FOR_LONGER_REFERENCE && (ptr[i] == 'A' || ptr[i] == 'C' || ptr[i] == 'T' || ptr[i] == 'G' || ptr[i] == 'N')) {
                printf("ERROR in read/ref-Pair %d: Reference is longer than read!\n", readCount);
                return true;
            }
            else
                break;
        }
        else if(ptr[i] != 'A' && ptr[i] != 'C' && ptr[i] != 'T' && ptr[i] != 'G' && ptr[i] != 'N') {
            printf("ERROR in read/ref-Pair %d: Character %d is not A,C,T,G or N\n", readCount, KmerLengthBPs + i + 1);
            return true;
        }
#else
        if(i > KmerLengthBPs) {
            if (CHECK_FOR_LONGER_REFERENCE && (ptr[i] == 'A' || ptr[i] == 'C' || ptr[i] == 'T' || ptr[i] == 'G')) {
                printf("ERROR in read/ref-Pair %d: Reference is longer than read!\n", readCount);
                return true;
            }
            else
                break;
        }
        else if(ptr[i] != 'A' && ptr[i] != 'C' && ptr[i] != 'T' && ptr[i] != 'G') {
            printf("ERROR in read/ref-Pair %d: Character %d is not A,C,T or G\n", readCount, KmerLengthBPs + i + 1);
            return true;
        }
#endif
    }

    return false;
}

//Reads the file and determines the lengths of the reads in bps and the required offsets in uints used when accessing the read
//Returns true if an error occures
bool determineLengthsAndOffsets(uint* ReadBPLengths, uint* ReadUintOffsets, int NumReads, const char * const filename, int singleRead) {
    FILE * fp;
    char * line = NULL;
    size_t len = 0;
    uint readLength;

    //try to open file
    fp = fopen(filename, "r");
    if (!fp){
        printf("Sorry, the file does not exist or you do not have access permission\n");
        exit(-1);
    }
    for(int this_read = 0; this_read < NumReads; this_read++) {//iterate over all reads/lines of the file
        ssize_t numCharacters = getline(&line, &len, fp);//read the line and store it in the line variable with the buffer length in the len variable
        
        char* tabPtr = strchr(line, '\t');
        if(tabPtr == NULL) { //Dumb check for missing tab -> more thorough checks done when actually reading the file 
            printf("ERROR in read/ref-Pair %d: Tab not found! Read and Reference must be seperated by tab\n", this_read + 1);
            return true;
        }

        //Calculate the read length
        readLength = tabPtr - line;

        if((singleRead == 1) && (this_read != 0) && (readLength != ReadBPLengths[0])) {
            printf("ERROR in read/ref-Pair %d: When using singleRead all references have to have the same length as the read!", this_read + 1);
            return true;
        }

        //Store length
        ReadBPLengths[this_read] = readLength;
        //Store the offset to this read
        if(this_read == 0)
            ReadUintOffsets[this_read] = 0;
        else
            ReadUintOffsets[this_read] = ReadBPLengths[this_read - 1]/bpInUint + (ReadBPLengths[this_read - 1] % bpInUint != 0) + ReadUintOffsets[this_read - 1];
    }

    ReadUintOffsets[NumReads] = readLength/bpInUint + (readLength % bpInUint != 0) + ReadUintOffsets[NumReads - 1]; //Store offset of the end

    return false;
}

//this implementation uses 4 bits to encode a single character => allows for more information than just ACTG, for example N (unknown base pair)
//Returns true if an error occures
bool readSequences(uint * ReadSeq, uint * RefSeq, int NumReads, uint* ReadBPLengths, uint* ReadUintOffsets, const char * const filename, int singleRead){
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
    for(int this_read = 0; this_read < NumReads; this_read++) {//iterate over all reads/lines of the file
	    ssize_t numCharacters = getline(&line, &len, fp);//read the line and store it in the line variable with the buffer length in the len variable
	    
        uint KmerLengthBPs = ReadBPLengths[this_read];
        if(checkLine(line, len, KmerLengthBPs, this_read + 1))
            return true;
        int read_offset = ReadUintOffsets[this_read]; //offset measured in uint due to which read is examined right now, 1 uint = 32 bit, 1 bp = 4 bit => 8 bp in 1 uint
	    //encoded as: AC ... = 0000 0010 within one uint. Basically BigEndian on word/array level. Thus the second uint stores bases 9-16
        //This encoding allows the use of clz operation
	    p = strtok(line, "\t");//breaks line using the delimiter "\t", returns pointer to first element (read)
	    
        if(singleRead == 0 || this_read == 0) { //Only read read for first read when doing singleRead
            for (int j = 0; j < KmerLengthBPs; j++) {
                switch(p[j]) {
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
                        break;
                    default: //Handles everything that isn't a real basepair -> N
                        SetBit(ReadSeq[j/bpInUint + read_offset], (bpInUint - 1 - j%bpInUint) * bpBits + 2); //0100
                        break;
                }
            }
            //fill with 1's to count it as an error when comparing a base (ACTG) against nothing
            for (int j = KmerLengthBPs; j < (KmerLengthBPs/bpInUint + (KmerLengthBPs % bpInUint != 0)) * bpInUint; j++) {
                ReadSeq[j/bpInUint + read_offset] |= ((bpBits == 4) ? 0x0F : 0x03 << ((bpInUint - 1 - j%bpInUint) * bpBits));
            }
        }

        p = strtok(NULL, "\t");//advances to the next string in the broken line, in this case the reference
        for (int j = 0; j < KmerLengthBPs; j++) {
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
                    break;
                default: //Handles everything that isn't a real basepair -> N
                    SetBit(ReadSeq[j/bpInUint + read_offset], (bpInUint - 1 - j%bpInUint) * bpBits + 2); //0100
                    break;
            }
        }
        for (int j = KmerLengthBPs; j < (KmerLengthBPs/bpInUint + (KmerLengthBPs % bpInUint != 0)) * bpInUint; j++) {
            RefSeq[j/bpInUint + read_offset] |= ((bpBits == 4) ? 0x0F : 0x03 << ((bpInUint - 1 - j%bpInUint) * bpBits));
        }
#if PRINT_READREF_FILE
        for (int k = 0; k < (KmerLengthBPs/bpInUint + (KmerLengthBPs % bpInUint != 0)); k++)
            printf(UINT_TO_ACGT_PATTERN, UINT_TO_ACGT(ReadSeq[k + read_offset]));
        printf("\n");
        for (int k = 0; k < (KmerLengthBPs/bpInUint + (KmerLengthBPs % bpInUint != 0)); k++)
            printf(UINT_TO_ACGT_PATTERN, UINT_TO_ACGT(RefSeq[k + read_offset]));
        printf("\n");
#endif
    }
    fclose(fp);
    return false;
}

//used when setting up cuda
void cudaCheckError(cudaError_t cudaStatus, const char* err) {
    if(cudaStatus != cudaSuccess) {
        fprintf(stderr, "Cuda Error: %s\n", err);
        cudaDeviceReset();
        exit(EXIT_FAILURE);
    }
}

int main(int argc, const char * const argv[]) {
    if (argc != 6 && argc != 7) {
        printf("Incorrect number of arguments..\n./Snake-on-GPU-long-read-kmer2 [ReadandRefFile] [#reads] [ErrorThreshold] [ThreadsPerRead] [kMerSizeInPercent] [Optinal: SingleRead(1 or 0)]\n");
        exit(-1);
    }
    
    uint NumReads = atoi(argv[2]); // Number of read/ref combinations
    const char * const filename = argv[1]; //filename of file with read and ref combinations
    uint ErrorThreshold = atoi(argv[3]);
    uint Concurrent_threads_In_Read = atoi(argv[4]);
    //should be a multiple of 32 if each thread does exactly the same thing => all warps are always full
    //the SNR problem is subdivided into Concurrent_threads_In_Read many blocks stacked on top of one another. Thus only 1/Concurrent_threads_In_Read many escape segments must be calculated by each read which is then combined after the longest is established for each part. Therefore there is no need to partition the read into chunks since plenty of threads will be concurrently active.

    int kMerSizeInPercent = atoi(argv[5]);
    if(kMerSizeInPercent >= 100) {
        printf("WARNING: kMerSize is greater or equal to 100%%, kMers are disabled!\n");
        kMerSizeInPercent = 100;
    }
    else if(kMerSizeInPercent <= 0) {
        printf("WARNING: kMerSize is less or equal to 0%%, kMers are disabled!\n");
        kMerSizeInPercent = 100;
    }
    uint singleRead = (argc == 6) ? 0 : atoi(argv[6]); //If this is 1, compare a single read against multiple references

    //get number of CUDA devices (GPUs)
    int device_count;
    cudaCheckError(cudaGetDeviceCount(&device_count), "Couldn't get device count!\n");
    if (device_count == 0) {
        fprintf(stderr, "gpuDeviceInit() CUDA error: no devices supporting CUDA.\n");
        exit(EXIT_FAILURE);
    }
    
    //select one GPU (with id = 0) to run kernel on
    int devID = 0;
    cudaCheckError(cudaSetDevice(devID), "Couldn't set device!");

    //Set cache configuration
    cudaCheckError(cudaDeviceSetCacheConfig(cudaFuncCachePreferL1), "Could not set prefered L1 cache config."); //More L1 cache, less shared memory,

    //Determine the lengths and offset required
    uint* ReadBPLengths = (uint*) calloc(NumReads * 8 + 1, sizeof(uint));
    uint* ReadUintOffsets = ReadBPLengths + NumReads;

    if(determineLengthsAndOffsets(ReadBPLengths, ReadUintOffsets, NumReads, filename, singleRead))
        exit(EXIT_FAILURE);

#if PRINT_KMER_DEBUG
    for(uint i = 0; i < NumReads; i++) {
        printf("Read at offset %d with length %d\n", ReadUintOffsets[i], ReadBPLengths[i]);
    }
#endif
    //print selected device with its properties
    cudaDeviceProp deviceProps; //struct with properties of CUDA device
    cudaCheckError(cudaGetDeviceProperties(&deviceProps, devID), "Couldn't get Device Properties");
    printf("GPU Device %d: \"%s\" with compute capability %d.%d\n\n", devID, deviceProps.name, deviceProps.major, deviceProps.minor);
    //memory allocation inside the host

    size_t Number_of_total_Uints = ReadUintOffsets[NumReads];
    printf("Total uints required: %zu\n", Number_of_total_Uints);

    uint* ReadSeq = (uint*) calloc((singleRead == 0) ? Number_of_total_Uints : ReadUintOffsets[1], sizeof(uint));//32 bit per uint, using a 4 bit encoding we thus have 8 base pairs per pointer
    uint* RefSeq = (uint*) calloc(Number_of_total_Uints, sizeof(uint));
 
    //read from file into host both the sequences and the references
    if(readSequences(ReadSeq, RefSeq, NumReads, ReadBPLengths, ReadUintOffsets, filename, singleRead))
        exit(EXIT_FAILURE);


    //memory allocation inside the device/GPU -> constants
    uint* Dev_ReadSeq; //Holds Read data
    uint* Dev_RefSeq;  //Holds Reference data
    uint* Dev_ReadUintOffset; //Holds where the whole read starts -> ReadUintOffsets
    uint* Dev_ReadLengthBps; //Holds the length of each read in bps

    //Changing during kernel execution
    uint* Dev_Results; //Holds the results of each read

    cudaCheckError(cudaMalloc((uint**)&Dev_ReadSeq, ((singleRead == 0) ? Number_of_total_Uints : ReadUintOffsets[1]) * sizeof(uint)), "ERROR: GPU does not have enough memory to hold the read and reference pairs! Reduce the number of reads or the size of each read.\n"); //second argument measures in bytes, thus multiplied by sizeof(uint)    
    
    cudaCheckError(cudaMalloc((uint**)&Dev_RefSeq, Number_of_total_Uints * sizeof(uint)), "ERROR: GPU does not have enough memory to hold the read and reference pairs! Reduce the number of reads or the size of each read.\n"); //second argument measures in bytes, thus multiplied by sizeof(uint)

    cudaCheckError(cudaMalloc((uint**)&Dev_ReadUintOffset, (NumReads + 1) * sizeof(uint)), "ERROR: GPU does not have enough memory to hold control data for each read\n");

    cudaCheckError(cudaMalloc((uint**)&Dev_Results, NumReads * sizeof(uint)), "ERROR: GPU does not have enough memory to hold control data for each read\n");
    cudaMemset(Dev_Results, 0, NumReads * sizeof(uint)); //Set status and results to 0

    cudaCheckError(cudaMalloc((uint**)&Dev_ReadLengthBps, ((singleRead == 0) ? NumReads : 1) * sizeof(uint)), "ERROR: GPU does not have enough memory to hold control data for each read\n");

    //option (SNR = 1) to save and later print the constructed SNR graph for each block
    uint* singNetRout = nullptr;
#if SNR
    int snr_ints = Number_of_total_Uints * (2 * ErrorThreshold + 1);
    cudaMalloc((uint**)&singNetRout, snr_ints * sizeof(uint));
    if(singNetRout == nullptr) {
        printf("ERROR: GPU does not have enough memory to hold the snr-graph! Disable the snr graph, reduce the number of reads or the size of each read.\n");
        exit(EXIT_FAILURE);
    }
    cudaMemset (singNetRout, (bpBits == 4) ? 0xCCCCCCCC : 0xFFFFFFFF, snr_ints * sizeof(uint)); //Initializes SNR to repeated 1100's to indicate with which part was not calculated, note thst this combination cannot be achieved by xor of ACTG
#endif

    //used to record the ellapsed time
    cudaEvent_t memTransferStart, memTransferEnd;
    float memTransferTime = 0;

    cudaEvent_t kernelStart, kernelEnd;
    float kernelTime = 0;

    cudaEventCreate(&memTransferStart);
    cudaEventCreate(&memTransferEnd);

    cudaEventCreate(&kernelStart);
    cudaEventCreate(&kernelEnd);

    /*
    *   Memory transfer
    */
    printf("Transfering %zu bytes\n", Number_of_total_Uints * sizeof(uint) * 2);

    cudaEventRecord(memTransferStart);
    //copy reads and reference to device memory (DRAM), then when it is used by kernel it is copied to a SMM (cache or register), also initializes result to 0
    cudaMemcpy(Dev_ReadSeq, ReadSeq, ((singleRead == 0) ? Number_of_total_Uints : ReadUintOffsets[1]) * sizeof(uint), cudaMemcpyHostToDevice);
    cudaMemcpy(Dev_RefSeq, RefSeq, Number_of_total_Uints * sizeof(uint), cudaMemcpyHostToDevice);
    cudaMemcpy(Dev_ReadUintOffset, ReadUintOffsets, (NumReads + 1) * sizeof(uint), cudaMemcpyHostToDevice);
    cudaMemcpy(Dev_ReadLengthBps, ReadBPLengths, ((singleRead == 0) ? NumReads : 1) * sizeof(uint), cudaMemcpyHostToDevice);

    cudaEventRecord(memTransferEnd);
    cudaDeviceSynchronize();

    //Calculate time used for memorytransfer
    cudaEventElapsedTime(&memTransferTime, memTransferStart, memTransferEnd);

    free(ReadSeq);
    free(RefSeq);//no longer needed since memory read/reference data is already copied to gpu

    /*
    *   Kernel
    */
    cudaEventRecord(kernelStart);
    SneakySnake<<<100 / kMerSizeInPercent * NumReads, Concurrent_threads_In_Read>>>(Dev_ReadSeq, Dev_RefSeq, Dev_ReadUintOffset, Dev_ReadLengthBps, Dev_Results, singNetRout, ErrorThreshold, kMerSizeInPercent, NumReads, singleRead);
    cudaEventRecord(kernelEnd);

    //Wait for the kernel to finish and add the time to the kernel time
    cudaDeviceSynchronize();
    cudaEventElapsedTime(&kernelTime, kernelStart, kernelEnd);

    /*
    *   Memory transfer: copy back results
    */

    uint* Results = (uint*) calloc(NumReads, sizeof(uint));

    cudaEventRecord(memTransferStart);
    //copy reads and reference to device memory (DRAM), then when it is used by kernel it is copied to a SMM (cache or register), also initializes result to 0
    cudaMemcpy(Results, Dev_Results, NumReads * sizeof(uint), cudaMemcpyDeviceToHost);

    cudaEventRecord(memTransferEnd);
    cudaDeviceSynchronize();

    //Calculate time used for memorytransfer
    float tmpTime;
    cudaEventElapsedTime(&tmpTime, memTransferStart, memTransferEnd);
    memTransferTime += tmpTime;

    /*
    *   Cleanup
    */ 

    //Delete event objects
    cudaEventDestroy(memTransferStart);
    cudaEventDestroy(memTransferEnd);
    cudaEventDestroy(kernelStart);
    cudaEventDestroy(kernelEnd);
    
    cudaFree(Dev_ReadSeq);//no longer needed since calculation is done
    cudaFree(Dev_RefSeq);
    cudaFree(Dev_ReadUintOffset);
    cudaFree(Dev_Results);
    cudaFree(Dev_ReadLengthBps);

    //writes the SNR Graph to a file if SNR = 1
#if SNR //does it also work if the ErrThreshold is surpassed? Just zeros after that... SEGMENTATION FAULT PROBABLY OCCURS SOMEWHERE HERE!!!
    uint* singNetRoutHost = (uint*) calloc(snr_ints, sizeof(uint));
    cudaMemcpy(singNetRoutHost, singNetRout, snr_ints * sizeof(uint), cudaMemcpyDeviceToHost);//also waits for kernel to finish ~ cudaDeviceSynchronize
    cudaFree(singNetRout);
    printf("store SNR Graph\n");
    FILE *fSNR = fopen("SNR_Graph", "wb");
    for (int block = 0; block < NumReads; block++) {
    	fprintf(fSNR, "SNR Graph of block %d \n", block);

        fprintf(fSNR, "                ");

        uint kMerSize = ReadBPLengths[block] * kMerSizeInPercent / 100;
        kMerSize = kMerSize - kMerSize % bpInUint; //Round down to next multiple of bpInUint

        for (int n = 0; n < ReadBPLengths[block]; n++) {
            if(n != 0 && n % kMerSize == 0)
                fprintf(fSNR, " ");
			if (n%10==0)
            fprintf(fSNR, "_%-9d",n);
		}
        fprintf(fSNR, "\n");
    	for (int r = 0; r < 2*ErrorThreshold + 1; r++) { 
    	    fprintf(fSNR, "row %10d: ", r - ErrorThreshold);
            int Number_of_Uints_in_read = ReadBPLengths[block]/bpInUint + (ReadBPLengths[block] % bpInUint != 0);
	        for (int pos = 0; pos < (Number_of_Uints_in_read); pos++) {
                if(kMerSizeInPercent != 100 && pos != 0 && pos % (kMerSize / bpInUint) == 0) {
#if !RUN_LAST_BLOCK_ALONE
                    if(pos * bpInUint + kMerSize < ReadBPLengths[block])
#endif
                    fprintf(fSNR, " ");
                }

                int index = ReadUintOffsets[block] * (2*ErrorThreshold+1) + (Number_of_Uints_in_read) * r + pos;
                int32_t data = singNetRoutHost[index];
#if SNR_HEX
                fprintf(fSNR, "%d %08X ", index, data);
#else
                fprintf(fSNR, BP_TO_BINARY_PATTERN, BP_TO_BINARY(data));
#endif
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
    for(int i = 0; i < NumReads; i++) {
	    printf("Result[%d] = %d\n", i, Results[i]);
        if(Results[i] <= ErrorThreshold)
          accepted += 1;
    }
    free(Results);
    printf("E: \t %d \t Accepted: \t %10d \t Rejected: \t %10d \t MemTransfer: \t %5.4f ms \t Kernel: \t %5.4f ms \t Sum: \t %5.4f ms GPU: %s\n", ErrorThreshold, accepted, NumReads - accepted, memTransferTime, kernelTime, memTransferTime + kernelTime, deviceProps.name);
    return 0;
}
