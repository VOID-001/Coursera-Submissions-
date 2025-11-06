# CUDA Image Processing Project

SRC = main.cpp kernels.cu image_utils.cpp
OBJ = $(SRC:.cpp=.o)
EXEC = cuda_image_processor

CXX = nvcc
CXXFLAGS = -O2 -std=c++11
LDFLAGS = `pkg-config --cflags --libs opencv`

all: $(EXEC)

$(EXEC): $(SRC)
	$(CXX) $(CXXFLAGS) $(SRC) -o $(EXEC) $(LDFLAGS)

clean:
	rm -f $(EXEC) *.o

