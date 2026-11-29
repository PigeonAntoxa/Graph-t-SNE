CXX      ?= g++
CC       ?= gcc
MATIO_CFLAGS := $(shell pkg-config --cflags matio 2>/dev/null)
MATIO_LIBS   := $(shell pkg-config --libs matio 2>/dev/null || echo -lmatio)
CXXFLAGS := -O3 -march=native -std=c++17 -Wall -Istarter $(MATIO_CFLAGS)

data.o: starter/data.c starter/data.h
	$(CC) -O2 -Wall -Istarter $(MATIO_CFLAGS) -c $< -o $@

tsne_seq: main.cpp tsne_core.h data.o
	$(CXX) $(CXXFLAGS) main.cpp data.o $(MATIO_LIBS) -o $@

clean:
	rm -f tsne_seq data.o
.PHONY: clean
