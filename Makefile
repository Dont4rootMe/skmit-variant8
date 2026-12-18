CXX = g++
MPICXX = mpic++
CXXFLAGS = -O3 -std=c++11 -Wall -Wextra -Wpedantic

.PHONY: all serial openmp mpi hybrid clean
all: serial openmp mpi hybrid
serial: bin/solver_seq
openmp: bin/solver_omp
mpi: bin/solver_mpi
hybrid: bin/solver_hybrid

bin:
	mkdir -p bin

bin/solver_seq: main.cpp | bin
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(LDFLAGS) -o $@

bin/solver_omp: main.cpp | bin
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -fopenmp $< $(LDFLAGS) -o $@

bin/solver_mpi: main.cpp | bin
	$(MPICXX) $(CPPFLAGS) $(CXXFLAGS) -DUSE_MPI $< $(LDFLAGS) -o $@

bin/solver_hybrid: main.cpp | bin
	$(MPICXX) $(CPPFLAGS) $(CXXFLAGS) -DUSE_MPI -fopenmp $< $(LDFLAGS) -o $@

clean:
	rm -f bin/solver_seq bin/solver_omp bin/solver_mpi bin/solver_hybrid
