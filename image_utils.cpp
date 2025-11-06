#include "image_utils.h"
#include <filesystem>

std::vector<std::string> get_image_files(const std::string& folder) {
    std::vector<std::string> files;
    for (const auto& entry : std::filesystem::directory_iterator(folder)) {
        if (entry.is_regular_file()) {
            auto path = entry.path().string();
            if (path.find(".jpg") != std::string::npos || path.find(".jpeg") != std::string::npos) {
                files.push_back(path);
            }
        }
    }
    return files;
}

cv::Mat read_image(const std::string& path) {
    return cv::imread(path, cv::IMREAD_COLOR);
}

void write_image(const std::string& path, const cv::Mat& img) {
    cv::imwrite(path, img);
}

