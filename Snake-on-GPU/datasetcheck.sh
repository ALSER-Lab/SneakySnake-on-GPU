#!/bin/bash
#This scipts checks a given datasets read and reference length

#1st argument is the dataset file
input=$1
#2nd argument is the read length in bases
expected_read_length=$(bc -l <<<"${2} * 2 + 1")

counter=0
errors=0
while IFS= read -r line
do
    counter=$(($counter + 1))
    line_length=${#line}

    split_line=(${line// / })

    if [ $line_length != $expected_read_length ];
    then
        echo "Read/Ref pair ${counter} has a different line length than expected. Expected: ${expected_read_length} Actual: ${line_length}"
        echo "Read length: ${#split_line[0]} Reference length: ${#split_line[1]}"
        errors=1
        break
    fi
done < "$input"

if [ $errors == 0 ];
then
    echo "All reads and references have the expected length."
fi