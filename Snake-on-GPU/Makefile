
all: Snake-on-GPU.cu
	nvcc -O3 -o Snake-on-GPU-long-read Snake-on-GPU-long-read.cu
	nvcc -O3 -D Nuints=8 -o Snake-on-GPU Snake-on-GPU.cu
	nvcc -O3 -o Snake-on-GPU-long-read-shared-memory-ref Snake-on-GPU-long-read-shared-memory-ref.cu
	nvcc -O3 -o Snake-on-GPU-long-read-shared-memory-read Snake-on-GPU-long-read-shared-memory-read.cu
	nvcc -O3 -lineinfo -o Snake-on-GPU-long-read-shared-memory-both Snake-on-GPU-long-read-shared-memory-both.cu
	nvcc -O3 -o Snake-on-GPU-long-read-two-phase Snake-on-GPU-long-read-two-phase.cu
	nvcc -O3 -lineinfo -o Snake-on-GPU-long-read-kmer Snake-on-GPU-long-read-kmer.cu
	nvcc -O3 -lineinfo -o Snake-on-GPU-long-read-kmer-tex Snake-on-GPU-long-read-kmer-tex.cu
	nvcc -O3 -lineinfo -o Snake-on-GPU-long-read-kmer-tex2 Snake-on-GPU-long-read-kmer-tex2.cu
	nvcc -O3 -lineinfo -o Snake-on-GPU-long-read-kmer2 Snake-on-GPU-long-read-kmer2.cu
	nvcc -O3 -lineinfo -o Snake-on-GPU-long-read-kmer2-earlyexit Snake-on-GPU-long-read-kmer2-earlyexit.cu

cluster: Snake-on-GPU.cu
	/usr/local/cuda-11.1/bin/nvcc -O3 -o Snake-on-GPU-long-read Snake-on-GPU-long-read.cu
	/usr/local/cuda-11.1/bin/nvcc -O3 -D Nuints=8 -o Snake-on-GPU Snake-on-GPU.cu
	/usr/local/cuda-11.1/bin/nvcc -O3 -o Snake-on-GPU-long-read-shared-memory-ref Snake-on-GPU-long-read-shared-memory-ref.cu
	/usr/local/cuda-11.1/bin/nvcc -O3 -o Snake-on-GPU-long-read-shared-memory-read Snake-on-GPU-long-read-shared-memory-read.cu
	/usr/local/cuda-11.1/bin/nvcc -O3 -o Snake-on-GPU-long-read-shared-memory-both Snake-on-GPU-long-read-shared-memory-both.cu
	/usr/local/cuda-11.1/bin/nvcc -O3 -o Snake-on-GPU-long-read-two-phase Snake-on-GPU-long-read-two-phase.cu
	/usr/local/cuda-11.1/bin/nvcc -O3 -o Snake-on-GPU-long-read-kmer Snake-on-GPU-long-read-kmer.cu
	/usr/local/cuda-11.1/bin/nvcc -O3 -o Snake-on-GPU-long-read-kmer-tex Snake-on-GPU-long-read-kmer-tex.cu
	/usr/local/cuda-11.1/bin/nvcc -O3 -o Snake-on-GPU-long-read-kmer-tex2 Snake-on-GPU-long-read-kmer-tex2.cu
	/usr/local/cuda-11.1/bin/nvcc -O3 -o Snake-on-GPU-long-read-kmer2 Snake-on-GPU-long-read-kmer2.cu
	/usr/local/cuda-11.1/bin/nvcc -O3 -o Snake-on-GPU-long-read-kmer2-earlyexit Snake-on-GPU-long-read-kmer2-earlyexit.cu

debug:
	nvcc -lineinfo -g -o Snake-on-GPU-long-read Snake-on-GPU-long-read.cu
	nvcc -lineinfo -g -o Snake-on-GPU-long-read-shared-memory-ref Snake-on-GPU-long-read-shared-memory-ref.cu
	nvcc -lineinfo -g -o Snake-on-GPU-long-read-shared-memory-read Snake-on-GPU-long-read-shared-memory-read.cu
	nvcc -lineinfo -g -o Snake-on-GPU-long-read-shared-memory-both Snake-on-GPU-long-read-shared-memory-both.cu
	nvcc -lineinfo -g -o Snake-on-GPU-long-read-two-phase Snake-on-GPU-long-read-two-phase.cu
	nvcc -lineinfo -g -o Snake-on-GPU-long-read-kmer Snake-on-GPU-long-read-kmer.cu
	nvcc -lineinfo -g -o Snake-on-GPU-long-read-kmer-tex Snake-on-GPU-long-read-kmer-tex.cu
	nvcc -lineinfo -g -o Snake-on-GPU-long-read-kmer-tex2 Snake-on-GPU-long-read-kmer-tex2.cu
	nvcc -lineinfo -g -o Snake-on-GPU-long-read-kmer2 Snake-on-GPU-long-read-kmer2.cu
	nvcc -lineinfo -g -o Snake-on-GPU-long-read-kmer2-earlyexit Snake-on-GPU-long-read-kmer2-earlyexit.cu
clean:
	rm -f *.o *~ \#* Snake-on-GPU
