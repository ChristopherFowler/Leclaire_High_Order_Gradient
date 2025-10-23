NVCC := nvcc
CPP := g++

# CUDA_ARCH is intentionally empty by default. Set it on the make command-line
# if you want to target a specific compute capability, for example:
#   make CUDA_ARCH="-arch=sm_75"
CUDA_ARCH ?=

SRCS := main.cpp spatial.cu
OBJS := main.o spatial.o

TARGET := conv_spatial

NVCCFLAGS := $(CUDA_ARCH) -O3 -Xcompiler "-fPIC" -std=c++11
NVCCLINKFLAGS := $(CUDA_ARCH) -O3 -Xcompiler "-fPIC" -std=c++11
CPPFLAGS := -O2 -std=c++11

CUDA_LIB ?= /usr/local/cuda/lib64
LDFLAGS := -L$(CUDA_LIB) -lcufft -lcuda -lcudart

all: $(TARGET)

$(TARGET): $(OBJS)
	$(NVCC) $(NVCCLINKFLAGS) -o $@ $^ $(LDFLAGS)

%.o: %.cu
	$(NVCC) $(NVCCFLAGS) -dc -o $@ $<

%.o: %.cpp
	$(CPP) $(CPPFLAGS) -c -o $@ $<

clean:
	rm -f *.o $(TARGET)

.PHONY: all clean
