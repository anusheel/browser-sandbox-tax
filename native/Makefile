CXX ?= g++
NVCC ?= /usr/local/cuda/bin/nvcc
CUDA_ARCH ?= sm_90

all: libfastui_avx512.so libfastui_cuda.so test_dlopen bench_all dlopen_bridge

libfastui_avx512.so: fastui_avx512.cpp composite_abi.h
	$(CXX) -O3 -march=native -mavx512f -mavx512bw -fopenmp -shared -fPIC -o $@ fastui_avx512.cpp

libfastui_cuda.so: fastui_cuda.cu composite_abi.h
	$(NVCC) -O3 -arch=$(CUDA_ARCH) --shared -Xcompiler -fPIC -o $@ fastui_cuda.cu

test_dlopen: test_dlopen.cpp composite_abi.h
	$(CXX) -O3 -o $@ test_dlopen.cpp -ldl

bench_all: bench_all.cpp composite_abi.h
	$(CXX) -O3 -o $@ bench_all.cpp -ldl

dlopen_bridge: dlopen_bridge.cpp composite_abi.h
	$(CXX) -O3 -o $@ dlopen_bridge.cpp -ldl

clean:
	rm -f libfastui_avx512.so libfastui_cuda.so test_dlopen bench_all dlopen_bridge

.PHONY: all clean
