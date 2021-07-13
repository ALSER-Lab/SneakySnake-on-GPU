#!/bin/bash

declare -a datasets=("LongReads-10K-0001-pairs.txt" "LongReads-100K-0001-pairs-padded.txt")
declare -a num_reads=(10000 2000)
declare -a error_thresholds=(5 7 10 15 20 30 40 50 60 70 80 90 100 200 300 400 500 600 700 800 900 1000 1100 1200 1300 1400 1500 1600 1700 1800 1900 2000 2100 2200 2300 2400 2500 2600 2700 2800 2900 3000)
declare -a threadblock_size=(8 16 32 64 128 192 256 320 384 448 512 576 640 704 768 832 896 960 1024)

gpu_path="$3Snake-on-GPU-long-read-kmer2"

result_path=$1
dataset_path=$2

num_datasets=${#datasets[@]}
num_error_thresholds=${#error_thresholds[@]}
num_threadblock_sizes=${#threadblock_size[@]}

declare -i number_of_runs=5

#For each dataset ${arraylength}
for (( i=0; i<${num_datasets}; i++ ));
do
    index=$(($i + 1))
    echo $index " / " ${num_datasets} " : " ${datasets[$i]}

    firstTime=true

    #For each error threshold
    for (( e=0; e<$num_error_thresholds; e++ ));
    do
        echo "Error threshold: " ${error_thresholds[$e]}
        diagonals=$((${error_thresholds[$e]} * 2 + 1))
        output_line="${error_thresholds[$e]};${diagonals}"

        #For each threadblock size
        for (( t=0; t<${num_threadblock_sizes}; t++ ));
        do
            echo "Threadblock size " ${threadblock_size[$t]}
            #Get dataset filename
            f="$(basename -- ${datasets[$i]})"

            #Create result filename
            f="TB_${threadblock_size[$t]}_$f"
            str="ET_${error_thresholds[$e]}_"
            f="$str$f"
            echo "$f"

            averageMemTransfer=0
            averageKernel=0
            average=0

            #Run multiple times
            for (( j=0; j<$number_of_runs; j++ ));
            do 
                echo "Run: $j"
                gpu="${gpu_path} ${dataset_path}${datasets[$i]} ${num_reads[$i]} ${error_thresholds[$e]} ${threadblock_size[$t]} 100"

                #Run the command
                gpu_res=$(${gpu})

                #Filter out the time it took
                run_time=$(grep 'Kernel:' <(echo "$gpu_res"))

                #Extract actual runtime
                #Split output by tabs

                arrRunTime=(${run_time// / })

                memTransfer=${arrRunTime[7]}
                kernel=${arrRunTime[10]}
                sum=${arrRunTime[13]}
                accepted=${arrRunTime[3]}
                rejected=${arrRunTime[5]}

                gpu_type=""
                for (( a=16; a<${#arrRunTime[@]}; a++ ));
                do
                    gpu_type="${gpu_type} ${arrRunTime[a]}"
                done

                averageMemTransfer=$(bc -l <<<"${averageMemTransfer}+${memTransfer}")
                averageKernel=$(bc -l <<<"${averageKernel}+${kernel}")
                average=$(bc -l <<<"${average}+${sum}")
            done
            averageMemTransfer=$(bc -l <<<"${averageMemTransfer}/${number_of_runs}")
            averageKernel=$(bc -l <<<"${averageKernel}/${number_of_runs}")
            average=$(bc -l <<<"${average}/${number_of_runs}")
            echo "Average MemTransfer: $averageMemTransfer ms Kernel: $averageKernel ms Sum: $average ms Accepted: $accepted Rejected: $rejected"
            output_line="${output_line};${averageKernel}"
        done
        f="$(basename -- ${datasets[$i]})"
        f="${gpu_type}_${f}"

        if [ $firstTime == true ];
        then
            firstTime=false
            header="ErrorThreshold;Diagonals"
            for (( t=0; t<${num_threadblock_sizes}; t++ ));
            do
                header="${header};${threadblock_size[$t]}"
            done
            echo ${header} > "${result_path}${f}"
        fi
        echo ${output_line} >> "${result_path}${f}"
    done
done