#include <cuda_runtime.h>
#include <opencv2/opencv.hpp>

// Simple CUDA blur kernel (3x3 box blur)
__global__ void blur_kernel(const uchar3* input, uchar3* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;
    int3 sum = {0, 0, 0};
    int count = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            int nx = x + dx, ny = y + dy;
            if (nx >= 0 && nx < width && ny >= 0 && ny < height) {
                uchar3 pix = input[ny * width + nx];
                sum.x += pix.x; sum.y += pix.y; sum.z += pix.z;
                ++count;
            }
        }
    }
    uchar3 out_pix;
    out_pix.x = sum.x / count;
    out_pix.y = sum.y / count;
    out_pix.z = sum.z / count;
    output[y * width + x] = out_pix;
}

// Simple CUDA edge detection kernel (Sobel)
__global__ void edge_kernel(const uchar3* input, uchar3* output, int width, int height) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x <= 0 || x >= width - 1 || y <= 0 || y >= height - 1) {
        output[y * width + x] = input[y * width + x];
        return;
    }
    int gx[3][3] = {{-1,0,1},{-2,0,2},{-1,0,1}};
    int gy[3][3] = {{-1,-2,-1},{0,0,0},{1,2,1}};
    int sum_x = 0, sum_y = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            uchar3 pix = input[(y+dy)*width + (x+dx)];
            int gray = (pix.x + pix.y + pix.z) / 3;
            sum_x += gx[dy+1][dx+1] * gray;
            sum_y += gy[dy+1][dx+1] * gray;
        }
    }
    int mag = min(255, (int)sqrtf(sum_x*sum_x + sum_y*sum_y));
    uchar3 out_pix = {mag, mag, mag};
    output[y * width + x] = out_pix;
}

// CPU fallback for blur using OpenCV
void blur_image_cpu(const cv::Mat& input, cv::Mat& output) {
    cv::blur(input, output, cv::Size(3, 3));
}

// CPU fallback for edge detection using OpenCV (Sobel)
void edge_detect_cpu(const cv::Mat& input, cv::Mat& output) {
    cv::Mat gray, grad_x, grad_y, abs_grad_x, abs_grad_y;
    cv::cvtColor(input, gray, cv::COLOR_BGR2GRAY);
    cv::Sobel(gray, grad_x, CV_16S, 1, 0, 3);
    cv::Sobel(gray, grad_y, CV_16S, 0, 1, 3);
    cv::convertScaleAbs(grad_x, abs_grad_x);
    cv::convertScaleAbs(grad_y, abs_grad_y);
    cv::Mat edge;
    cv::addWeighted(abs_grad_x, 0.5, abs_grad_y, 0.5, 0, edge);
    cv::cvtColor(edge, output, cv::COLOR_GRAY2BGR);
}

// Host wrappers
void blur_image_cuda(const cv::Mat& input, cv::Mat& output) {
    int width = input.cols, height = input.rows;
    output.create(height, width, CV_8UC3);
    uchar3 *d_in, *d_out;
    cudaMalloc(&d_in, width * height * sizeof(uchar3));
    cudaMalloc(&d_out, width * height * sizeof(uchar3));
    cudaMemcpy(d_in, input.ptr(), width * height * sizeof(uchar3), cudaMemcpyHostToDevice);
    dim3 block(16,16), grid((width+15)/16, (height+15)/16);
    blur_kernel<<<grid, block>>>(d_in, d_out, width, height);
    cudaMemcpy(output.ptr(), d_out, width * height * sizeof(uchar3), cudaMemcpyDeviceToHost);
    cudaFree(d_in); cudaFree(d_out);
}

void edge_detect_cuda(const cv::Mat& input, cv::Mat& output) {
    int width = input.cols, height = input.rows;
    output.create(height, width, CV_8UC3);
    uchar3 *d_in, *d_out;
    cudaMalloc(&d_in, width * height * sizeof(uchar3));
    cudaMalloc(&d_out, width * height * sizeof(uchar3));
    cudaMemcpy(d_in, input.ptr(), width * height * sizeof(uchar3), cudaMemcpyHostToDevice);
    dim3 block(16,16), grid((width+15)/16, (height+15)/16);
    edge_kernel<<<grid, block>>>(d_in, d_out, width, height);
    cudaMemcpy(output.ptr(), d_out, width * height * sizeof(uchar3), cudaMemcpyDeviceToHost);
    cudaFree(d_in); cudaFree(d_out);
}

// Fallback to CPU if CUDA is not available
void blur_image(const cv::Mat& input, cv::Mat& output) {
    #ifdef USE_CUDA
    blur_image_cuda(input, output);
    #else
    blur_image_cpu(input, output);
    #endif
}

void edge_detect(const cv::Mat& input, cv::Mat& output) {
    #ifdef USE_CUDA
    edge_detect_cuda(input, output);
    #else
    edge_detect_cpu(input, output);
    #endif
}
