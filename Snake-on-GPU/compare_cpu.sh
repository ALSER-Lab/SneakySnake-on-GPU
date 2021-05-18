#!/bin/bash

declare -a datasets=("../Datasets/ERR240727_1_E40_30000Pairs.txt" "../Datasets/ERR240727_1_E2_30000Pairs.txt" "../Datasets/random_17bp.txt" "../Datasets/short39bp.txt" "../Datasets/LongSequences_100K_PBSIM_10Pairs.txt" "../Datasets/LongSequences_10K_PBSIM_10Pairs.txt")
declare -a read_lengths=(100 100 17 39 100000 10000)
declare -a error_thresholds=(10 10 5 7 20000 2000)
declare -a num_reads=(30000 30000 1 2 10 10)

gpu_path="./Snake-on-GPU-long-read-kmer"
cpu_path="../../SneakySnake/SneakySnake/main"

arraylength=${#datasets[@]}

for (( i=0; i<${arraylength}; i++ ));
do
    echo $i " / " ${arraylength} " : " ${datasets[$i]}
    
    set -- ${read_lengths[$i]} ${datasets[$i]}

    gpu="${gpu_path} ${read_lengths[$i]} ${datasets[$i]} ${num_reads[$i]} ${error_thresholds} 32 ${read_lengths[$i]}"

    cpu="${cpu_path} 2 ${read_lengths[$i]} ${read_lengths[$i]} ${read_lengths[$i]} ${datasets[$i]} ${num_reads[$i]} 16 ${error_thresholds}"

    echo "Running on gpu..."
    gpu_res=$(${gpu})
    
    echo "Running on cpu..."
    cpu_res=$(${cpu})

    echo "Comparing:"
    difference=$(diff  <(echo "$gpu_res" ) <(echo "$cpu_res"))
    filtered=$(grep 'Result' <(echo "$difference"))

    if [ -z "$filtered" ]
    then
        printf "GPU and CPU results match!\n"
    else
        printf "GPU and CPU results do not match!\n"
        printf "$(sort <(echo "${filtered}"))\n"
    fi
done