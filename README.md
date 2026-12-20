# SneakySnake-on-GPU
Enabling long read pre-alignment filtering using Snake-on-GPU, Tobias Senti, Juan Gomez Luna, Mohammed Alser

Table of different versions:
| Versions                                  | Description                                                                                                                                                                                                                                 |
|-------------------------------------------|---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------|
| Snake-on-GPU.cu                           | This is the original version of SneakySnake for GPU implemented by Mohammed Alser.                                                                                                                                                          |
| Snake-on-GPU-long-read.cu                 | Improved version by Nicolas Menet. Can be used with very long reads/reference pairs.                                                                                                                                                        |
| Snake-on-GPU-long-read-two-phase.cu       | This variant of the Snake-On-GPU is similar to Snake-On-GPU-long-read, but we split the calculation into two phases. As it turns out, this method is not only slower but also **wrong**. The calculation of checkpoints cannot be split up. |
| Snake-on-GPU-long-read-shared-memory-*.cu | These use different forms of shared memory as an optimization attempt, but were not successful.                                                                                                                                             |
| Snake-on-GPU-long-read-kmer.cu            | Initial support for KMERs, but are not implemented in a good way &rightarrow; way to much overhead.                                                                                                                                        |
| Snake-on-GPU-long-read-kmer-tex*.cu       | Loading the data into texture memory was tried, but didn't seem to improve anything.                                                                                                                                                        |
| Snake-on-GPU-long-read-kmer2.cu           | **Final and best version.** Changed the way KMERs are handled and is the version which should be used.                                                                                                                                         |
| Snake-on-GPU-long-read-kmer2-earlyexit.cu | Implements early exit: When a KMER exceeds the error threshold, all other KMERs also stop being calculated. Should be better for longer reads when using KMERs, but requires additional overhead.                                           |

Todo:
- [x] 23.3.21 Fix trailing dashes in SNR-Graph -> seems to be fixed
- [x] 30.3.21 Fix the algorithm for error thresholds larger than 7
- [x] 13.4.21
    - [x] Find CPU error with special sequence -> Input data was wrong, also changed the order of the printed rows
    - [x] Swap Read and Ref such that the Reference does not move and the Read gets shifted -> Consistent with CPU-Implementation
    - [x] Write automated test script which compares the output of the GPU-Implementation with the CPU-Implementation
    - [x] Additional check of the input file: Correct format
    - [x] Add warning if the error threshold is more than 20% of the read length
    - [x] Add basepair count to SNR_GRAPH
- [x] 20.4.21
    - [x] Shared memory variant
        - [x] Simply copy everything to shared memory
        - [x] Page shared memory if the required size is larger then the available one, although loading new pages is slow
    - [x] 2 Phase variant, with the goal that threads aren't running idle as soon as they reached a checkpoint -> Loadbalancing
        - [x] 1st Phase: Calculate checkpoints per row/thread
        - [x] 2nd Phase: Extract total amount of errors -> not correct for all cases(errorthresholds and number of threads)
- [x] 27.4.21
    - [x] Sketch the Two-Phase algorithm on paper
    - [x] Add to each variant a short description
    - [x] Fix 2nd Phase: gives different results for different number of threads => unfixable, algorithm not usable

- [x]  4.5.21
    - [x] Fix "old" Snake-on-GPU => forked, fixed and created pull request
        Original message:

        While I am not familiar with his domain, the output results (#accepted) vary when changing the CUDA block size (#threads in a block) in https://github.com/CMU-SAFARI/SneakySnake/tree/master/Snake-on-GPU.

        It doesn’t make sense, so I think the issue is

        //int Number_of_blocks_inside_each_kernel = ceil(NumReads / Concurrent_threads_In_Block);

        int Number_of_blocks_inside_each_kernel = (NumReads + Concurrent_threads_In_Block - 1) / Concurrent_threads_In_Block;

        The paper has been published, but I feel I should point it out privately and conscientiously. If I am not right about the change, please let your student explain that the #accepted change with the block size.

    - [x] Focus on shared memory
        - Should read or ref be loaded into shared memory? -> If any, then probably read for really long sequences, ~10K
    - [x] Support KMerSize -> split read into blocks and add results together

- [x] 11.5.21
    - [x] Nsight Visual Profiler & nvprof
        - [x] Check cache usage / shared memory usage / occupancy
        - [x] Load both into shared memory
    
    - [x] Check Juan's two phase method

    - [x] Check KMER implementation
        - [x] fix blocklength calculation
        - [x] verify results -> done for short39bp.txt

    - [x] Correct SNR implementation for reprocessed blocks

    - [x] Support variable read length -> somewhat works, but SNR needs some bug fixing

- [x] 18.5.21
    - [x] Variable read length: Fixed SNR addressing
    - [x] Compare kmer implementation to cpu implementation
        - [x] Continuous calculation of blocks: 
            At the moment we split the read into kmersize blocks and handle them as if they were completely seperate reads -> We put 1s where we shift outside of the read
            In the cpu this isn't the case, there the border between two adjacent blocks gets handled specially.
            Should be an easy fix. More or less was...
        - [x] How does the cpu implementation handle the last block? => Runs last block as a larger one
        - [x] Algorithm is still wrong -> if the read ends with 01, it seems as if the last 1 does not get counted as a checkpoint
        - [x] Do they match? -> Yes, modified compare_cpu to include kmer

    - [x] Escape length in shared memory instead of main memory
    - [x] Optional kMer Debug information

- [x] 25.5.21
    - [x] SNR printing: Shift numbered index when a space between kMers is added

    - [x] Combine memory allocations

    - [x] Parsing: Add support for N in input file

    - [x] Speed comparison with CPU(Singlethreaded & Multithreaded), Local gpu and cluster
        - 100, 10K, 100K, 1 Million -> 10 Reads, 20% Error Threshold, kMers: Around 5 kmers for 100000, around the order of magnitude: 100 -> 2, 10000 -> 4
        - Mixed
        - Timing: Memory Transfer & Kernel

- [x]  1.6.21 
    - [x] Use whole file for 1M, 30M for E2 and E40
        - Cluster GPU & CPU
        - CPU: 16 and 64 Threads
        - 16 threads on fury0 and locally
        - 64 threads on kratos10
        - Increase Pairs -> find boundaries / crossover of time
        - 4.6 min for 100 1M

    - [x] Sanity check of input variables: Amount of memory not sufficient & ...


- [x] 11.6.21

    - [x] Timing in sections: memory transfer, preprocessing, kernel, kmerOverhead
        - [x] GPU new
        - [x] GPU old

    - [x] Run benchmarks again:
        - [x] Update benchmark script
        - [x] Update benchmark script for 1M
        - [x] Create benchmark script for old Sneak-on-GPU with 100 bp
        - [x] Run benchmarks
                - Use kratos10 for cpu runs -> error in 64 threads, ran on only 24 core machine
                - slurm: node isolation

    - [x] Mixed, for example 1000 1M BPs and 1000 100 BPs mixed in same file.
    
    - [x] Optimization
        - [x] Check nvvp optimization hints -> Check with Juan
        - [x] Shared memory/Cache config
            Since at the moment were not using shared memory in the kmer variant, we can increase the L1 cache size and decrease the amount of shared memory.
        - [x] Test using texture memory for read and reference
            - Normal:   Average PreProcessing: 108.58470 ms MemTransfer: 244.73996 ms Kernel: 17120.65936 ms KmerOverhead: 0 ms Sum: 17473.98438 ms
            - Texture:  Average PreProcessing: 108.33312 ms MemTransfer: 242.36664 ms Kernel: 15012.56854 ms KmerOverhead: 0 ms Sum: 15363.26834 ms

- [x] 15.6.21
    - [x] - Why was the old gpu faster? -> probably ran on other gpu, now printing the gpu with the results and these make sense.

    - [x] New KMer scheduling -> kernel takes next kmer to process from a list
        - 20 ErrorThreshold 30million E2 on GTX 1060
            - 50% KMER
                - New KMER:  Time:   2001.5679 ms    Accepted 29817252 -> around 16 times faster
                - Old KMER:  Time:   32515.2109 ms   Accepted 29817252
        - With new KMer implementation using texture memory slows it down instead of making it faster.

    - [x] Fix all compile warnings

    - [x] Rerun benchmarks
        - Why is the TITAN V slower for length 1M, but not for length 100?
            - TITAN V 
                - Memory Bandwidth  651.3 GB/s
                - Base Clock        1200 MHz
                - Boost Clock       1455 MHz
            - RTX 2080 TI
                - Memory Bandwidth  616.0 GB/s 
                - Base Clock        1350 MHz
                - Boost Clock       1545 MHz

            - TITAN V has a bit higher memory bandwidth than RTX 2080 TI, but lower clock speeds -> threadblocks take long to execute, 
              so higher frequency is more important than memory bandwidth?

- [x] 24.6.21
    - [x]
        - Try with examples where the diagonals more match the amount of threads in one block 32
        - Find the optimum threadblock size
            -> Variable granularity: formula for threadblocksize

- [x] 8.7.21
    - [x] Remove atomicExchange as all threads write the same value
        ./Snake-on-GPU-long-read-kmer2 ../Datasets/LongReads-10K-0001-pairs.txt 10000 2000 1024 100
        With:
            E:       2000    Accepted:             9008      Rejected:              992      MemTransfer:    8.2712 ms       Kernel:         2405.8757 ms    Sum:    2414.1470 ms GPU: GeForce GTX 1060 6GB
        Without:
            E:       2000    Accepted:             9008      Rejected:              992      MemTransfer:    8.2249 ms       Kernel:         2194.4116 ms    Sum:    2202.6365 ms GPU: GeForce GTX 1060 6GB

    - [x] Recheck/Rerun the threadblock heuristics

    - [x] Check for ErrorThreshold at each checkpoint -> has another kmer finished already, then we can also stop
        - Has a bit of overhead, but as we expect most reads will not be similar it should be better to do it than not.

        Examples:
        ./Snake-on-GPU-long-read-kmer2 ../Datasets/LongReads-10K-0001-pairs.txt 10000 2000 1024 100
            E:       2000    Accepted:             9008      Rejected:              992      MemTransfer:    8.3359 ms       Kernel:         2212.9612 ms    Sum:    2221.2971 ms GPU: GeForce GTX 1060 6GB
        ./Snake-on-GPU-long-read-kmer2 ../Datasets/LongReads-10K-0001-pairs.txt 10000 2000 1024 50
            E:       2000    Accepted:             9008      Rejected:              992      MemTransfer:    8.5315 ms       Kernel:         2669.6018 ms    Sum:    2678.1333 ms GPU: GeForce GTX 1060 6GB

        ./Snake-on-GPU-long-read-kmer2-earlyexit ../Datasets/LongReads-10K-0001-pairs.txt 10000 2000 1024 100
            E:       2000    Accepted:             9108      Rejected:              892      MemTransfer:    8.2139 ms       Kernel:         2912.9175 ms    Sum:    2921.1313 ms GPU: GeForce GTX 1060 6GB

        ./Snake-on-GPU-long-read-kmer2-earlyexit ../Datasets/LongReads-10K-0001-pairs.txt 10000 2000 1024 50
            E:       2000    Accepted:             9008      Rejected:              992      MemTransfer:    8.1919 ms       Kernel:         3169.3047 ms    Sum:    3177.4966 ms GPU: GeForce GTX 1060 6GB

- [x] 4.10.21
    - [x] Allow for comparison of single read against multiple references
        - [x] Add this feature to cpu versions to be able to compare results
        - [x] Add this feature to gpu version
        - [x] Compare and verify results

Optional/Future tasks/improvements:

    - [ ] One threadblock calculates multiple kmers but with multiple warps, for example one warp per kmer
        - Then the early termination/result accumulation could be done in shared memory -> reduces atomic operations

    - [ ] Comparing 2bit and 4bit encoding
        - 2bit encoding should reduce the required amount of memory to copy and also allow us to compare twice as many bases with one pass

    - [ ] Load and process the file in chunks -> not needed if used in a pipeline

    - [ ] Short39:
        Why do cpu and gpu differ?

    - [ ] Commenting of code

