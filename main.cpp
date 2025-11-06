#include <iostream>
#include <string>
#include <vector>
#include <filesystem>
#include <opencv2/opencv.hpp>
#include "image_utils.h"

// CUDA kernel declarations
void blur_image_cuda(const cv::Mat& input, cv::Mat& output);
void edge_detect_cuda(const cv::Mat& input, cv::Mat& output);

// Function declarations for CPU/CUDA fallback
void blur_image(const cv::Mat& input, cv::Mat& output);
void edge_detect(const cv::Mat& input, cv::Mat& output);

int main(int argc, char* argv[]) {
    std::string input_dir, output_dir;
    bool do_blur = false, do_edge = false;
    // Simple CLI parsing
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--input" && i + 1 < argc) input_dir = argv[++i];
        else if (arg == "--output" && i + 1 < argc) output_dir = argv[++i];
        else if (arg == "--blur") do_blur = true;
        else if (arg == "--edge") do_edge = true;
    }
    if (input_dir.empty() || output_dir.empty() || (!do_blur && !do_edge)) {
        std::cout << "Usage: ./cuda_image_processor --input <input_dir> --output <output_dir> [--blur] [--edge]\n";
        return 1;
    }
    std::vector<std::string> files = get_image_files(input_dir);
    std::filesystem::create_directories(output_dir);
    for (const auto& file : files) {
        cv::Mat img = read_image(file);
        if (img.empty()) {
            std::cout << "Failed to read: " << file << std::endl;
            continue;
        }
        if (do_blur) {
            cv::Mat blurred;
            blur_image(img, blurred);
            std::string out_path = output_dir + "/blur_" + std::filesystem::path(file).filename().string();
            write_image(out_path, blurred);
        }
        if (do_edge) {
            cv::Mat edged;
            edge_detect(img, edged);
            std::string out_path = output_dir + "/edge_" + std::filesystem::path(file).filename().string();
            write_image(out_path, edged);
        }
    }
    std::cout << "Processing complete. Output saved to " << output_dir << std::endl;
    return 0;
}
