CXX = g++
CXXFLAGS = -O3 -std=c++11 -Wall -Wextra -Wpedantic

.PHONY: all serial clean
all: serial
serial: bin/solver_seq

bin/solver_seq: main.cpp
	mkdir -p bin
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) $< $(LDFLAGS) -o $@

clean:
	rm -f bin/solver_seq
