#!/bin/bash
#Benches length 100
#Arguments: resultspath datasetpath programpath

declare -a datasets=("ERR240727_1_E2_30million.txt" "ERR240727_1_E40_30million.txt")
declare -a num_reads=(30000000 30000000)
declare -a error_thresholds_20=(20 20)
declare -a error_thresholds_10=(10 10)
declare -a kmer_percent=(100 50 20)

gpu_path="$3/Snake-on-GPU-long-read-kmer2"

result_path=$1
dataset_path=$2

num_datasets=${#datasets[@]}
num_kmers=${#kmer_percent[@]}
num_error_thresholds=2

declare -i number_of_runs=1

#For each kmer
for (( k=0; k<$num_kmers; k++ ));
do
    kmer=${kmer_percent[$k]}
    echo "Kmer in percent: $kmer%"

    #For each error threshold
    for (( e=0; e<$num_error_thresholds; e++ ));
    do
        if [ $e == 0 ]
        then
            error_thresholds=("${error_thresholds_10[@]}")
            echo "10% Error thresholds"
        elif [ $e == 1 ]
        then
            error_thresholds=("${error_thresholds_20[@]}")
            echo "20% Error thresholds"
        else
            echo "ERROR"
        fi

        #For each dataset ${arraylength}
        for (( i=0; i<${num_datasets}; i++ ));
        do
            index=$(($i + 1))
            echo $index " / " ${num_datasets} " : " ${datasets[$i]}

            averageMemTransfer=0
            averageKernel=0
            average=0

            #Run multiple times
            for (( j=0; j<$number_of_runs; j++ ));
            do 
                echo "Run: $j"
                gpu="${gpu_path} ${dataset_path}${datasets[$i]} ${num_reads[$i]} ${error_thresholds[$i]} 32 $kmer"

                #Run the command
                gpu_res=$(${gpu})

                #Filter out the time it took
                run_time=$(grep 'Kernel:' <(echo "$gpu_res"))

                #Split output by tabs
                arrRunTime=(${run_time// / })

                gpu_type=""
                for (( a=16; a<${#arrRunTime[@]}; a++ ));
                do
                    gpu_type="${gpu_type} ${arrRunTime[a]}"
                done

                f="$(basename -- ${datasets[$i]})"

                #Create result filename
                f="_ET_${error_thresholds[$i]}_${f}"
                kmerstr="KMER_${kmer}"
                f="${gpu_type}${kmerstr}${f}"

                #Write result to file
                if [ $j == 0 ]
                then
                    echo $run_time > "$result_path$f"
                else
                    echo $run_time >> "$result_path$f"
                fi

                #Extract actual runtime

                memTransfer=${arrRunTime[7]}
                kernel=${arrRunTime[10]}
                sum=${arrRunTime[13]}
                accepted=${arrRunTime[3]}
                rejected=${arrRunTime[5]}

                averageMemTransfer=$(bc -l <<<"${averageMemTransfer}+${memTransfer}")
                averageKernel=$(bc -l <<<"${averageKernel}+${kernel}")
                average=$(bc -l <<<"${average}+${sum}")
            done

            averageMemTransfer=$(bc -l <<<"${averageMemTransfer}/${number_of_runs}")
            averageKernel=$(bc -l <<<"${averageKernel}/${number_of_runs}")
            average=$(bc -l <<<"${average}/${number_of_runs}")
            echo "Average MemTransfer: $averageMemTransfer ms Kernel: $averageKernel ms Sum: $average ms Accepted: $accepted Rejected: $rejected"
            echo "Average MemTransfer: $averageMemTransfer ms Kernel: $averageKernel ms Sum: $average ms Accepted: $accepted Rejected: $rejected" >> "$result_path$f"
        done
    done
done
