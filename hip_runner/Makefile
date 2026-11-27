HIPCC ?= hipcc
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra -Wpedantic

.PHONY: all clean

all: run_verified_co

run_verified_co: run_verified_co.cpp
	$(HIPCC) $(CXXFLAGS) -o $@ $<

clean:
	rm -f run_verified_co
