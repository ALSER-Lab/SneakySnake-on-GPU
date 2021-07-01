#!/bin/bash

declare -a datasets=("../Datasets/ERR240727_1_E40_30000Pairs.txt" "../Datasets/ERR240727_1_E2_30000Pairs.txt" "../Datasets/random_17bp.txt" "../Datasets/short39bp.txt" "../Datasets/LongSequences_100K_PBSIM_10Pairs.txt" "../Datasets/LongSequences_10K_PBSIM_10Pairs.txt")
declare -a read_lengths=(100 100 17 39 100000 10000)
declare -a error_thresholds=(10 10 5 7 20000 2000)
declare -a num_reads=(30000 30000 1 2 10 10)
declare -a gpu_kmer=(33 33 100 100 20 20)
declare -a cpu_kmer=(32 32 17 39 20000 2000)

gpu_path="./Snake-on-GPU-long-read-kmer2"
cpu_path="../../SneakySnake/SneakySnake/main"

arraylength=${#datasets[@]}

for (( i=0; i<${arraylength}; i++ ));
do
    index=$(($i + 1))
    echo $index " / " ${arraylength} " : " ${datasets[$i]}
    
    set -- ${read_lengths[$i]} ${datasets[$i]}

    gpu="${gpu_path} ${datasets[$i]} ${num_reads[$i]} ${error_thresholds[$i]} 32 ${gpu_kmer[$i]}"

    cpu="${cpu_path} 2 ${cpu_kmer[$i]} ${read_lengths[$i]} ${read_lengths[$i]} ${datasets[$i]} ${num_reads[$i]} 16 ${error_thresholds[$i]}"

    echo "Running on gpu..."
    gpu_res=$(${gpu})
    
    echo "Running on cpu..."
    cpu_res=$(${cpu})

    echo "Comparing:"
    difference=$(diff  <(echo "$gpu_res" ) <(echo "$cpu_res"))
    filtered=$(grep 'Result\[' <(echo "$difference"))

    if [ -z "$filtered" ]
    then
        printf "GPU and CPU results match!\n"
    else
        printf "GPU and CPU results do not match!\n"
        printf "$(sort <(echo "${filtered}"))\n"
    fi
done