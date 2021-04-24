# Snake-on-GPU-Spring2021
Enabling long read pre-alignment filtering using Snake-on-GPU, Tobias Senti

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
- [ ] 20.4.21
    - [x] Shared memory variant
        - [x] Simply copy everything to shared memory
        - [x] Page shared memory if the required size is larger then the available one, although loading new pages is slow
    - [ ] 2 Phase variant, with the goal that threads aren't running idle as soon as they reached a checkpoint -> Loadbalancing
        - [ ] 1st Phase: Calculate checkpoints per row/thread
        - [ ] 2nd Phase: Extract total amount of errors