
all: Snake-on-GPU.cu
	/usr/local/cuda-11.1/bin/nvcc -o Snake-on-GPU-long-read Snake-on-GPU-long-read.cu
	/usr/local/cuda-11.1/bin/nvcc -o Snake-on-GPU-long-read-shared-memory Snake-on-GPU-long-read-shared-memory.cu
#	/usr/local/cuda-10.1/bin/nvcc -D Nuints=8 -o Snake-on-GPU Snake-on-GPU.cu
clean:
	rm -f *.o *~ \#* Snake-on-GPU
