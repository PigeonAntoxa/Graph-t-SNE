# make seq | omp | pth | cilk | all
CXX      ?= g++
CC       ?= gcc
CILKCXX  ?= /opt/opencilk-3.0.0/bin/clang++
MATIO_CFLAGS := $(shell pkg-config --cflags matio 2>/dev/null)
MATIO_LIBS   := $(shell pkg-config --libs matio 2>/dev/null || echo -lmatio)
OPT      := -O3 -march=native -std=c++17 -Wall -Istarter $(MATIO_CFLAGS)
SRC      := main.cpp tsne_core.h par.h

all: tsne_seq tsne_omp tsne_pth tsne_cilk
seq: tsne_seq
omp: tsne_omp
pth: tsne_pth
cilk: tsne_cilk

data.o: starter/data.c starter/data.h
	$(CC) -O2 -Wall -Istarter $(MATIO_CFLAGS) -c $< -o $@

tsne_seq: $(SRC) data.o
	$(CXX) $(OPT) main.cpp data.o $(MATIO_LIBS) -o $@
tsne_omp: $(SRC) data.o
	$(CXX) $(OPT) -fopenmp -DPAR_OMP main.cpp data.o $(MATIO_LIBS) -o $@
tsne_pth: $(SRC) data.o
	$(CXX) $(OPT) -pthread -DPAR_PTHREADS main.cpp data.o $(MATIO_LIBS) -o $@
tsne_cilk: $(SRC) data.o
	$(CILKCXX) $(OPT) -fopencilk -DPAR_CILK main.cpp data.o $(MATIO_LIBS) -o $@

clean:
	rm -f tsne_seq tsne_omp tsne_pth tsne_cilk data.o
.PHONY: all seq omp pth cilk clean
