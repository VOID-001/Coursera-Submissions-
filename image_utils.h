#ifndef IMAGE_UTILS_H
#define IMAGE_UTILS_H

#include <string>
#include <vector>
#include <opencv2/opencv.hpp>

std::vector<std::string> get_image_files(const std::string& folder);
cv::Mat read_image(const std::string& path);
void write_image(const std::string& path, const cv::Mat& img);

#endif // IMAGE_UTILS_H

