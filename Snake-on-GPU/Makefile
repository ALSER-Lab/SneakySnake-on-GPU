
all: Snake-on-GPU.cu
	nvcc -O3 -o Snake-on-GPU-long-read Snake-on-GPU-long-read.cu
	nvcc -o Snake-on-GPU-long-read-shared-memory Snake-on-GPU-long-read-shared-memory.cu
	nvcc -D Nuints=8 -o Snake-on-GPU Snake-on-GPU.cu

debug:
	nvcc -g -o Snake-on-GPU-long-read Snake-on-GPU-long-read.cu
clean:
	rm -f *.o *~ \#* Snake-on-GPU
