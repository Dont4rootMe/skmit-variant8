CXX = g++
MPICXX = mpic++
NVCC ?= nvcc
ARCH ?= sm_60
HOST_COMP ?= mpicc
NVCCFLAGS ?= -O3 -std=c++11 --fmad=false
SRC := $(if $(wildcard src/main.cpp),src/,)
ifeq ($(filter $(ARCH),sm_35 sm_60),)
$(error ARCH must be sm_35 or sm_60)
endif
CXXFLAGS = -O3 -std=c++11 -Wall -Wextra -Wpedantic
CPPFLAGS =
LDFLAGS =

.PHONY: all serial openmp mpi hybrid cuda mpi_cuda clean bin/solver_mpi_cuda
all: serial openmp mpi hybrid cuda
serial: bin/solver_seq
openmp: bin/solver_omp
mpi: bin/solver_mpi
hybrid: bin/solver_hybrid
cuda mpi_cuda: bin/solver_mpi_cuda

bin:
	mkdir -p bin

bin/solver_seq: $(SRC)main.cpp | bin
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(LDFLAGS) -o $@

bin/solver_omp: $(SRC)main.cpp | bin
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fopenmp $< $(LDFLAGS) -o $@

bin/solver_mpi: $(SRC)main.cpp | bin
	$(MPICXX) $(CPPFLAGS) $(CXXFLAGS) -DUSE_MPI $< $(LDFLAGS) -o $@

bin/solver_hybrid: $(SRC)main.cpp | bin
	$(MPICXX) $(CPPFLAGS) $(CXXFLAGS) -DUSE_MPI -fopenmp $< $(LDFLAGS) -o $@

bin/solver_mpi_cuda: $(SRC)solver_cuda.cu | bin
	$(NVCC) $(CPPFLAGS) $(NVCCFLAGS) -arch=$(ARCH) -ccbin $(HOST_COMP) -DOMPI_SKIP_MPICXX=1 $< $(LDFLAGS) -lstdc++ -lm -o $@

clean:
	rm -f bin/solver_seq bin/solver_omp bin/solver_mpi bin/solver_hybrid bin/solver_mpi_cuda
