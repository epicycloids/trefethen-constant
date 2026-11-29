# Builds the two native libraries into build/.
#
# GMP and FLINT must be visible to the compiler.  If they are installed in a
# private prefix, pass it through the usual variables, for example
#   make CPPFLAGS=-I$PREFIX/include LDFLAGS="-L$PREFIX/lib -Wl,-rpath,$PREFIX/lib"

CXX ?= c++
CXXFLAGS ?= -O3 -std=c++17 -fopenmp -fPIC

all: build/libtail.so build/libhead.so

build/libtail.so: native/tail_factors.cpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -shared $< $(LDFLAGS) -lflint -lgmp -o $@

build/libhead.so: native/head_product.cpp
	mkdir -p build
	$(CXX) $(CXXFLAGS) $(CPPFLAGS) -shared $< $(LDFLAGS) -lgmp -o $@

clean:
	rm -rf build

.PHONY: all clean
