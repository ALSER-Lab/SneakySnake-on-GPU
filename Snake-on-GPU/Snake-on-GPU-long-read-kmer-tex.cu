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

#define RUN_LAST_BLOCK_ALONE 0  //If this is 1, the remainder of the read when divided by the kMerSize gets run as its own block
                                // => n kMerSize blocks and one smaller than kMerSize block is calculated.
                                //If this is 0, the block just before the remainder gets increased by the remainder (used by the cpu implementation) 
                                // => n-1 kMerSize blocks and one larger than kMerSize block is calculated.
                                //Example: Read/Ref pair with length 100 and kMerSizeInPercent 33
                                //If this is 1: Blocks with length 32, 32, 32 and 4 are calculated
                                //If this is 0: Blocks with length 32, 32, 36 are calculated

#define CHECK_FOR_LONGER_REFERENCE 0 //If this is 1, then an error is thrown if the reference is longer than the read
#define PRINT_KMER_DEBUG 0 //0 disables it, if this is 1 debug information regarding the processing of the kMer-blocks gets printed

//#define BitVal(data,y)      ((data>>y) & 1)    // Return Data.Y value
#define SetBit(data,y)     (data |= (1 << y))    // Set Data.Y   to 1
//#define UnsetBit(data,y)  (data &= ~(1 << y))    // Set Data.Y   to 0

#define bpBits 4
#define bpInUint (8*((int) sizeof(uint))/bpBits) //number of basepairs in uint (using a 4 bit encoding)

//0000 => 0, everything else => 1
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
__global__ void SneakySnake(cudaTextureObject_t ReadTex, cudaTextureObject_t RefTex, uint* BlockLengths, uint* StartIndices, uint* Dev_Results, uint* singNetRout, int ErrThreshold, uint* LastResults, uint* Original_Read_Lengths_In_BPs, uint* OriginalIndex, uint kMerOffsetInPercent, uint* OriginalOffsets)
{
    //threadId.x, blockId.x, blockDim.x, gridDim.x
#if PRINT
    printf("DEBUG %d,%d: running kernel with thread %d/%d in block %d/%d \n", threadIdx.x, blockIdx.x, threadIdx.x, blockDim.x, blockIdx.x, gridDim.x);
#endif

    int ReadLength = BlockLengths[blockIdx.x];
    int Number_of_Uints_inside_each_read = ReadLength/bpInUint + (ReadLength % bpInUint != 0); //The length of this block/read

    int AccumulatedErrs = LastResults[blockIdx.x];//errors over whole read, set by all threads to avoid another synchronization and used to detect early finish of function

    int start = StartIndices[blockIdx.x];///where the read starts
    int end = start + Number_of_Uints_inside_each_read; //where the next read will start (just after this read ends)


    uint originalIndex = OriginalIndex[blockIdx.x];
    int original_Read_Length_In_Uints = (int) Original_Read_Lengths_In_BPs[originalIndex]/bpInUint + (Original_Read_Lengths_In_BPs[originalIndex] % bpInUint != 0); //Length of the complete read
    int original_Read_Offsets = (int) OriginalOffsets[originalIndex]; //Where the complete read starts

    //printf("Block length %d Read length %d Original Start %d\n", Number_of_Uints_inside_each_read, original_Read_Length_In_Uints, original_Read_Offsets);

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

                //printf("Start %d position %d, start+position %d\n", start, position, start+position);

		        RefTmp = tex1Dfetch<uint>(RefTex, start + position); //Dev_RefSeq[start + position];
                
                //printf("index %d: Tex: %d Array: %d\n", start + position, tex1Dfetch<uint>(RefTex, start + position), Dev_RefSeq[start + position]);
                int RefPos = start + position + row/bpInUint;
		        if (row > 0) {//net insertion/shift right
			        //if (RefPos >= end)
                    if (RefPos >= original_Read_Offsets + original_Read_Length_In_Uints)
                        ReadTmp = 0xffffffff;
			        else
				        ReadTmp = tex1Dfetch<uint>(ReadTex, RefPos); //Dev_ReadSeq[RefPos];
			
			        //if (RefPos+1 >= end)//outside bounds, thus 1111 will be used to not have an accidental match
                    if (RefPos+1 >= original_Read_Offsets + original_Read_Length_In_Uints)
			            ReadTmpHelp = 0xffffffff;
			        else
			            ReadTmpHelp = tex1Dfetch<uint>(ReadTex, RefPos + 1); //Dev_ReadSeq[RefPos + 1];

			        ReadTmp = ReadTmp << bpBits * (absRow % bpInUint);
			        ReadTmp = ReadTmp | (ReadTmpHelp >>  bpBits * (bpInUint - absRow % bpInUint));
		        } else {//deletion/shift left
			        if (RefPos < original_Read_Offsets)
                    //if (RefPos < start)
				        ReadTmp = 0xffffffff;
			        else
                        ReadTmp = tex1Dfetch<uint>(ReadTex, RefPos); //Dev_ReadSeq[RefPos];
			
			        if (RefPos-1 < original_Read_Offsets)//outside bounds, thus 1111 will be used to not have an accidental match
                    //if (RefPos-1 < start)
			            ReadTmpHelp = 0xffffffff;
			        else
			            ReadTmpHelp = tex1Dfetch<uint>(ReadTex, RefPos - 1); //Dev_ReadSeq[RefPos - 1];

			        ReadTmp = ReadTmp >> bpBits * (absRow % bpInUint);
			        ReadTmp = ReadTmp | (ReadTmpHelp <<  bpBits * (bpInUint - absRow % bpInUint));
		        }

		        xorComparison = ReadTmp ^ RefTmp;

#if SNR //saving into SNR graph for later printing
                uint snrStart = OriginalOffsets[originalIndex] * (2*ErrThreshold+1); //Where the snr of this read starts in memory

                uint row_index = original_Read_Length_In_Uints * (row+ErrThreshold); //Where the current row starts in memory

                uint columnOffsetInUints = original_Read_Length_In_Uints * kMerOffsetInPercent / 100; //Where in the current row this kmerblock starts

                uint position_index = columnOffsetInUints + position;

                uint snr_index = snrStart + row_index + position_index;

                if(position_index >= 0 && position_index < original_Read_Length_In_Uints) {
                    uint output = xorComparison;
                    if (start + position == end-1) {
                        output |= 0xCCCCCCCC & (0xFFFFFFFF >> (32 - __ffs(output)));
                    }
                    
                    singNetRout[snr_index] = output;
                }
#endif

		        if (start + position == end-1) {//additional bits (outside read) are set to 0 (shouldn't be counted)
			        xorComparison = xorComparison & (0xFFFFFFFF << ((ReadLength % bpInUint)*bpBits));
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
        }//end for (int row = -ErrorThreshold + (2*ErrorThreshold+1)/blockDim.x*threadId.x; row < -ErrorThreshold + (2*ErrorThreshold+1)/blockDim.x*(threadId.x+1))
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
        if (threadIdx.x == 0)
            atomicExch(&escapeLength, 0);//resetting escapeLength to 0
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
    }//end while (start + checkpoint/bpInUint < end)//in each iteration one checkpoint is established 

    if (threadIdx.x == 0)
        Dev_Results[blockIdx.x] = AccumulatedErrs;

#if PRINT
    printf("DEBUG %d,%d: execution of kernel with thread %d in block %d has terminated \n", threadIdx.x, blockIdx.x, threadIdx.x, blockIdx.x);
#endif
}

//Checks a give line for the correct format
//Returns true if an error is found
bool checkLine(char* line, int length, int ReadLength, int readCount) {
    if(strchr(line, '\t') == NULL) {
        printf("ERROR in read/ref-Pair %d: Tab not found! Read and Reference must be seperated by tab\n", readCount);
        return true;
    }

    for(int i = 0; i < ReadLength; i++) {
        if(line[i] != 'A' && line[i] != 'C' && line[i] != 'T' && line[i] != 'G' && line[i] != 'N') {
            printf("ERROR in read/ref-Pair %d: Character %d is not A,C,T,G or N\n", readCount, i + 1);
            return true;
        }
    }

    char* ptr = strchr(line, '\t');
    for(int i = 1; ptr[i] != '\n'; i++) {
        if(i > ReadLength) {
            if (CHECK_FOR_LONGER_REFERENCE && (ptr[i] == 'A' || ptr[i] == 'C' || ptr[i] == 'T' || ptr[i] == 'G' || ptr[i] == 'N')) {
                printf("ERROR in read/ref-Pair %d: Reference is longer than read!\n", readCount);
                return true;
            }
            else
                break;
        }
        else if(ptr[i] != 'A' && ptr[i] != 'C' && ptr[i] != 'T' && ptr[i] != 'G' && ptr[i] != 'N') {
            printf("ERROR in read/ref-Pair %d: Character %d is not A,C,T,G or N\n", readCount, ReadLength + i + 1);
            return true;
        }
    }

    return false;
}

//Reads the file and determines the lengths of the reads in bps and the required offsets in uints used when accessing the read
//Returns true if an error occures
bool determineLengthsAndOffsets(uint* ReadBPLengths, uint* ReadUintOffsets, int NumReads, const char * const filename) {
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
bool readSequences(uint * ReadSeq, uint * RefSeq, int NumReads, uint* ReadBPLengths, uint* ReadUintOffsets, const char * const filename){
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
	    
        uint ReadLength = ReadBPLengths[this_read];
        if(checkLine(line, len, ReadLength, this_read + 1))
            return true;
        int read_offset = ReadUintOffsets[this_read]; //offset measured in uint due to which read is examined right now, 1 uint = 32 bit, 1 bp = 4 bit => 8 bp in 1 uint
	    //encoded as: AC ... = 0000 0010 within one uint. Basically BigEndian on word/array level. Thus the second uint stores bases 9-16
        //This encoding allows the use of clz operation
	    p = strtok(line, "\t");//breaks line using the delimiter "\t", returns pointer to first element (read)
	    for (int j = 0; j < ReadLength; j++) {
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
        for (int j = ReadLength; j < (ReadLength/bpInUint + (ReadLength % bpInUint != 0)) * bpInUint; j++) {
            ReadSeq[j/bpInUint + read_offset] |= (0x0F << ((bpInUint - 1 - j%bpInUint) * bpBits));
        }
	    p = strtok(NULL, "\t");//advances to the next string in the broken line, in this case the reference
	    for (int j = 0; j < ReadLength; j++) {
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
	    for (int j = ReadLength; j < (ReadLength/bpInUint + (ReadLength % bpInUint != 0)) * bpInUint; j++) {
            RefSeq[j/bpInUint + read_offset] |= (0x0F << ((bpInUint - 1 - j%bpInUint) * bpBits));
        }
#if PRINT_READREF_FILE
        for (int k = 0; k < (ReadLength/bpInUint + (ReadLength % bpInUint != 0)); k++)
            printf(UINT_TO_ACGT_PATTERN, UINT_TO_ACGT(ReadSeq[k + read_offset]));
        printf("\n");
        for (int k = 0; k < (ReadLength/bpInUint + (ReadLength % bpInUint != 0)); k++)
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
    if (argc != 6) {
        printf("Incorrect number of arguments..\n./Snake-on-GPU-long-read [ReadandRefFile] [#reads] [ErrorThreshold] [ThreadsPerRead] [kMerSizeInPercent]\n");
        exit(-1);
    }
    
    //int ReadLength = atoi(argv[1]);//Length of reads measured in base pairs, at the same time this is also the length of a potential reference sequences that could match
    int NumReads = atoi(argv[2]); // Number of read/ref combinations
    const char * const filename = argv[1]; //filename of file with read and ref combinations
    int ErrorThreshold = atoi(argv[3]);
    int Concurrent_threads_In_Read = atoi(argv[4]); 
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
    cudaDeviceSetCacheConfig(cudaFuncCachePreferL1); //More L1 cache, less shared memory,
    //For ERR240727_1_E2_30million.txt
    //without   Average PreProcessing: 32.83616000000000000000 ms MemTransfer: 242.40570000000000000000 ms Kernel: 17257.11252000000000000000 ms KmerOverhead: 0 ms Sum: 17532.35430000000000000000 ms
    //with      Average PreProcessing: 32.80540000000000000000 ms MemTransfer: 242.38520000000000000000 ms Kernel: 17166.56212000000000000000 ms KmerOverhead: 0 ms Sum: 17441.75272000000000000000 ms

    //Determine the lengths and offset required
    uint* ReadBPLengths;
    cudaHostAlloc ((uint**)&ReadBPLengths, (NumReads * 8 + 1) * sizeof(uint), cudaHostAllocMapped);

    if(ReadBPLengths == nullptr) {
        printf("ERROR: GPU does not have enough memory! Reduce the number of reads or the size of each read.\n");
        exit(EXIT_FAILURE);
    }

    uint* ReadUintOffsets = ReadBPLengths + NumReads;

    if(determineLengthsAndOffsets(ReadBPLengths, ReadUintOffsets, NumReads, filename))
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

    uint* ReadSeq = (uint*) calloc(Number_of_total_Uints, sizeof(uint));//32 bit per uint, using a 4 bit encoding we thus have 8 base pairs per pointer
    uint* RefSeq = (uint*) calloc(Number_of_total_Uints, sizeof(uint));
 
    //read from file into host both the sequences and the references
    if(readSequences(ReadSeq, RefSeq, NumReads, ReadBPLengths, ReadUintOffsets, filename))
        exit(EXIT_FAILURE);


    //memory allocation inside the device/GPU
    uint* Dev_ReadSeq;
    uint* Dev_RefSeq;
    
    cudaMalloc((uint**)&Dev_ReadSeq, Number_of_total_Uints * sizeof(uint)); //second argument measures in bytes, thus multiplied by sizeof(uint)
    if(Dev_ReadSeq == nullptr) {
        printf("ERROR: GPU does not have enough memory to hold the read and reference pairs! Reduce the number of reads or the size of each read.\n");
        exit(EXIT_FAILURE);
    }
    
    cudaMalloc((uint**)&Dev_RefSeq, Number_of_total_Uints * sizeof(uint)); //second argument measures in bytes, thus multiplied by sizeof(uint)
    if(Dev_RefSeq == nullptr) {
        printf("ERROR: GPU does not have enough memory to hold the read and reference pairs! Reduce the number of reads or the size of each read.\n");
        exit(EXIT_FAILURE);
    }
    //option (SNR = 1) to save and later print the constructed SNR graph for each block
    uint* singNetRout = nullptr;
#if SNR
    int snr_ints = Number_of_total_Uints * (2 * ErrorThreshold + 1);
    cudaMalloc((uint**)&singNetRout, snr_ints * sizeof(uint));
    if(singNetRout == nullptr) {
        printf("ERROR: GPU does not have enough memory to hold the snr-graph! Disable the snr graph, reduce the number of reads or the size of each read.\n");
        exit(EXIT_FAILURE);
    }
    cudaMemset (singNetRout, 0xCCCCCCCC, snr_ints * sizeof(uint)); //Initializes SNR to repeated 1100's to indicate with which part was not calculated, note thst this combination cannot be achieved by xor of ACTG
#endif

    //Memory directly visible from host and device -> mapped
    uint* ReadIndices = ReadUintOffsets + NumReads + 1;
    uint* Results = ReadIndices + NumReads;//Result from comparison
    uint* LastResults = Results + NumReads; //Previous results
    uint* StartIndex = LastResults + NumReads; //Index per Thread block where in memory it should start
    uint* BlockLength = StartIndex + NumReads; //Length per Thread block
    uint* OriginalIndex = BlockLength + NumReads; //Stores the original index of the read when we reprocess a new block

    //used to record the ellapsed time
    cudaEvent_t preProcessingStart, preProcessingEnd;
    float preProcessingTime = 0;
    
    cudaEvent_t memTransferStart, memTransferEnd;
    float memTransferTime = 0;

    cudaEvent_t kernelStart, kernelEnd;
    float kernelTime = 0;

    cudaEvent_t kmerOverheadStart, kmerOverheadEnd;
    float kmerOverheadTime = 0;

    cudaEventCreate(&preProcessingStart);
    cudaEventCreate(&preProcessingEnd);

    cudaEventCreate(&memTransferStart);
    cudaEventCreate(&memTransferEnd);

    cudaEventCreate(&kernelStart);
    cudaEventCreate(&kernelEnd);

    cudaEventCreate(&kmerOverheadStart);
    cudaEventCreate(&kmerOverheadEnd);

    /*
    *   PreProcessing:    Setting up control data for the kernel call, mainly kmer related stuff
    */
    cudaEventRecord(preProcessingStart);

    for(uint i = 0; i < NumReads; i++) {
        if(kMerSizeInPercent == 100)
            BlockLength[i] = ReadBPLengths[i];
        else {
            uint kMerSize = ReadBPLengths[i] * kMerSizeInPercent / 100;
            kMerSize = kMerSize - kMerSize % 8;
            BlockLength[i] = kMerSize;
        }
        StartIndex[i] = ReadUintOffsets[i]; // + kMerSize / 8; //Where each read starts
        LastResults[i] = 0; //Last results should be zero
        OriginalIndex[i] = i;
#if PRINT_KMER_DEBUG
        printf("BlockLength %d StartIndex %d OriginalIndex %d\n", BlockLength[i], StartIndex[i], OriginalIndex[i]);
#endif
    }
#if PRINT
    printf("read/ref have been successfully read");
#endif
    cudaEventRecord(preProcessingEnd);

    /*
    *   Memory transfer
    */
    printf("Transfering %zu bytes\n", Number_of_total_Uints * sizeof(uint) * 2);

    cudaEventRecord(memTransferStart);
    //copy reads and reference to device memory (DRAM), then when it is used by kernel it is copied to a SMM (cache or register), also initializes result to 0
    cudaMemcpy(Dev_ReadSeq, ReadSeq, Number_of_total_Uints * sizeof(uint), cudaMemcpyHostToDevice);
    cudaMemcpy(Dev_RefSeq, RefSeq, Number_of_total_Uints * sizeof(uint), cudaMemcpyHostToDevice);

    cudaEventRecord(memTransferEnd);
    cudaDeviceSynchronize();

    /*
    *   Texture stuff
    */

    // Texture description
    cudaResourceDesc readResDesc;
    memset(&readResDesc, 0, sizeof(readResDesc));
    readResDesc.resType = cudaResourceTypeLinear;
    readResDesc.res.linear.devPtr = Dev_ReadSeq;
    readResDesc.res.linear.desc.f = cudaChannelFormatKindUnsigned;
    readResDesc.res.linear.desc.x = 32; // bits per channel
    readResDesc.res.linear.sizeInBytes = Number_of_total_Uints * sizeof(uint);

    cudaResourceDesc refResDesc;
    memset(&refResDesc, 0, sizeof(refResDesc));
    refResDesc.resType = cudaResourceTypeLinear;
    refResDesc.res.linear.devPtr = Dev_RefSeq;
    refResDesc.res.linear.desc.f = cudaChannelFormatKindUnsigned;
    refResDesc.res.linear.desc.x = 32; // bits per channel
    refResDesc.res.linear.sizeInBytes = Number_of_total_Uints * sizeof(uint);

    cudaTextureDesc texDesc;
    memset(&texDesc, 0, sizeof(texDesc));
    texDesc.readMode = cudaReadModeElementType;

    cudaTextureDesc texDesc2;
    memset(&texDesc2, 0, sizeof(texDesc2));
    texDesc2.readMode = cudaReadModeElementType;

    // create texture object: we only have to do this once!
    cudaTextureObject_t readTex;
    cudaTextureObject_t refTex;
    printf("%s\n", cudaGetErrorString(cudaCreateTextureObject(&readTex, &readResDesc, &texDesc, NULL)));
    printf("%s\n", cudaGetErrorString(cudaCreateTextureObject(&refTex, &refResDesc, &texDesc2, NULL)));

    free(ReadSeq);
    free(RefSeq);//no longer needed since memory read/reference data is already copied to gpu

    /*
    *   Kernel: process first BlockLength sized block
    */
    cudaEventRecord(kernelStart);
    SneakySnake<<<NumReads, Concurrent_threads_In_Read>>>(readTex, refTex, BlockLength, StartIndex, Results, singNetRout, ErrorThreshold, LastResults, ReadBPLengths, OriginalIndex, 0, ReadUintOffsets);
    cudaEventRecord(kernelEnd);

    //Calculate time used for preprocessing and memorytransfer, as we have to wait for the kernel to finish anyways.
    float tmpTime = 0;
    cudaEventElapsedTime(&preProcessingTime, preProcessingStart, preProcessingEnd);

    cudaEventElapsedTime(&memTransferTime, memTransferStart, memTransferEnd);

    //Wait for the kernel to finish and add the time to the kernel time
    cudaDeviceSynchronize();
    cudaEventElapsedTime(&kernelTime, kernelStart, kernelEnd);

    if(kMerSizeInPercent != 100) {
        //Process next blocks -> start kmerOverhead timing
        cudaEventRecord(kmerOverheadStart);

        uint* finalResults = (uint*) malloc(NumReads * sizeof(uint)); //Results which we update each time we process a new block
        for(int i = 0; i < NumReads; i++)
            finalResults[i] = Results[i];

#if RUN_LAST_BLOCK_ALONE
        for(int kMerIndex = 1; kMerIndex * kMerSizeInPercent < 100; kMerIndex++) {
#else
        for(int kMerIndex = 1; 100 - kMerIndex * kMerSizeInPercent >= kMerSizeInPercent; kMerIndex++) {
#endif
            //Check if result is smaller than ErrorThreshold -> add it to the next block
            int num_reads_to_process = 0;
            for(uint i = 0; i < NumReads; i++) {
#if PRINT_KMER_DEBUG
                printf("Read %d result %d\n", i, finalResults[i]);
#endif
                if(finalResults[i] <= ErrorThreshold || !EARLY_EXIT) {
                    //Add it to the next block
                    uint kMerSize = ReadBPLengths[i] * kMerSizeInPercent / 100;

                    kMerSize = kMerSize - kMerSize % 8; //Round down to next multiple of 8

                    uint blockLength = kMerSize;

#if RUN_LAST_BLOCK_ALONE
                    int remaining = ReadBPLengths[i] - kMerIndex * kMerSize;
                    if(remaining < kMerSize) {
                        blockLength = remaining;
                    }
#else
                    int remaining = ReadBPLengths[i] - (kMerIndex+1) * kMerSize;
#if PRINT_KMER_DEBUG
                    printf("Remaining after this kmer: %d\n", remaining);
#endif
                    if(remaining < kMerSize && remaining > 0) {
#if PRINT_KMER_DEBUG
                        printf("Increased block length\n");
#endif
                        blockLength += remaining;
                    }
#endif

                    BlockLength[num_reads_to_process] = blockLength; //Setup length of block //Might be wrong

                    StartIndex[num_reads_to_process] = ReadUintOffsets[i] + kMerSize * kMerIndex / 8;
                    LastResults[num_reads_to_process] = finalResults[i];
                    OriginalIndex[num_reads_to_process] = i; //Save the index so we can update the correct result
#if PRINT_KMER_DEBUG
                    printf("added to next block kmerindex %d\n", kMerIndex);
                    printf("BlockLength: %d StartIndex %d LastResults: %d originalIndex %d\n", BlockLength[num_reads_to_process], StartIndex[num_reads_to_process], LastResults[num_reads_to_process], OriginalIndex[num_reads_to_process]);
#endif
                    num_reads_to_process += 1;
                }
            }
            if(num_reads_to_process == 0) {
#if PRINT_KMER_DEBUG
                printf("Early exit, no more kmers to process\n");
#endif
                //Stop kmerOverhead timer
                cudaEventRecord(kmerOverheadEnd);
                cudaEventElapsedTime(&tmpTime, kmerOverheadStart, kmerOverheadEnd);
                kmerOverheadTime += tmpTime;
                break; //If all results exceed the error threshould, the there is no need to go on
            }
#if PRINT_KMER_DEBUG
            printf("%d reads to reprocess\n", num_reads_to_process);
#endif
            //Stop kmerOverhead timer
            cudaEventRecord(kmerOverheadEnd);

            //Process next block -> start kernel timer
            cudaEventRecord(kernelStart);
            SneakySnake<<<num_reads_to_process, Concurrent_threads_In_Read>>>(readTex, refTex, BlockLength, StartIndex, Results, singNetRout, ErrorThreshold, LastResults, ReadBPLengths, OriginalIndex, kMerIndex * kMerSizeInPercent, ReadUintOffsets);
            cudaEventRecord(kernelEnd);

            //While we wait for the kernel to finish, we can calculate the kmeroverhead
            cudaEventElapsedTime(&tmpTime, kmerOverheadStart, kmerOverheadEnd);
            kmerOverheadTime += tmpTime;
            cudaDeviceSynchronize();

            //Add new kernel time to total kernel time
            cudaEventElapsedTime(&tmpTime, kernelStart, kernelEnd);
            kernelTime += tmpTime;

            //Update results -> start kmerOverhead timer
            cudaEventRecord(kmerOverheadStart);
            for(int i = 0; i < num_reads_to_process; i++) {
#if PRINT_KMER_DEBUG
                printf("Read %d new result %d\n", i, Results[i]);
                printf("Original index %d\n", OriginalIndex[i]);
#endif
                finalResults[OriginalIndex[i]] = Results[i]; //Update the result at the correct index
            }
        }
#if PRINT_KMER_DEBUG
        for(int i = 0; i < NumReads; i++) {
            printf("Final results: Read %d errors %d\n", i, finalResults[i]);
        }
#endif
        for(int i = 0; i < NumReads; i++) {
            Results[i] = finalResults[i];
#if PRINT_KMER_DEBUG
            printf("%d %d\n", Results[i], finalResults[i]);
#endif
        }
        free(finalResults);
    }
    //Delete texture objects
    cudaDestroyTextureObject(readTex);
    cudaDestroyTextureObject(refTex);

    //Delete event objects
    cudaEventDestroy(preProcessingStart);
    cudaEventDestroy(preProcessingEnd);
    cudaEventDestroy(memTransferStart);
    cudaEventDestroy(memTransferEnd);
    cudaEventDestroy(kernelStart);
    cudaEventDestroy(kernelEnd);
    cudaEventDestroy(kmerOverheadStart);
    cudaEventDestroy(kmerOverheadEnd);
    
    cudaFree(Dev_ReadSeq);//no longer needed since calculation is done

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
        kMerSize = kMerSize - kMerSize % 8; //Round down to next multiple of 8

        for (int n = 0; n < ReadBPLengths[block]; n++) {
            if(n != 0 && n % kMerSize == 0)
                fprintf(fSNR, " ",n);
			if (n%10==0)
            fprintf(fSNR, "_%-9d",n);
		}
        fprintf(fSNR, "\n");
    	for (int r = 0; r < 2*ErrorThreshold + 1; r++) { 
    	    fprintf(fSNR, "row %10d: ", r - ErrorThreshold);
            int Number_of_Uints_in_read = ReadBPLengths[block]/bpInUint + (ReadBPLengths[block] % bpInUint != 0);
	        for (int pos = 0; pos < (Number_of_Uints_in_read); pos++) {
                if(kMerSizeInPercent != 100 && pos != 0 && pos % (kMerSize / 8) == 0) {
#if !RUN_LAST_BLOCK_ALONE
                    if(pos * 8 + kMerSize < ReadBPLengths[block])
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
    cudaFreeHost(ReadBPLengths);
    printf("E: \t %d \t Accepted: \t %10d \t Rejected: \t %10d \t PreProcessing: \t %5.4f ms \t MemTransfer: \t %5.4f ms \t Kernel: \t %5.4f ms \t KmerOverhead: \t %5.4f ms \t Sum: \t %5.4f ms \n", ErrorThreshold, accepted, NumReads - accepted, preProcessingTime, memTransferTime, kernelTime, kmerOverheadTime, preProcessingTime + memTransferTime + kernelTime + kmerOverheadTime);
    return 0;
}
