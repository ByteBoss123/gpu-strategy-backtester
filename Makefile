ARCH ?= sm_75
all: bin/backtest_cpu bin/backtest_gpu
bin/backtest_cpu: src/backtest_cpu.cpp src/bt_core.h ; mkdir -p bin && g++ -O3 -march=native -fopenmp -std=c++17 $< -o $@
bin/backtest_gpu: src/backtest_gpu.cu src/bt_core.h ; mkdir -p bin && nvcc -O3 -std=c++17 -arch=$(ARCH) -lineinfo $< -o $@
clean: ; rm -rf bin
