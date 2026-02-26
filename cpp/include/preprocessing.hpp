#pragma once

#include <array>
#include <filesystem>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace kitchenguard {

struct ModelManifest {
  int input_width = 0;
  int input_height = 0;
  std::array<int, 3> padding_color{114, 114, 114};
  float confidence_threshold = 0.25F;
  bool end2end = true;
  std::vector<std::string> classes;
  std::string onnx_sha256;
};

struct LetterboxTransform {
  int original_width = 0;
  int original_height = 0;
  int input_width = 0;
  int input_height = 0;
  float scale = 0.0F;
  int pad_left = 0;
  int pad_top = 0;
};

struct PreprocessedFrame {
  cv::Mat tensor;
  LetterboxTransform transform;
};

struct Detection {
  cv::Rect box;
  float confidence = 0.0F;
  int class_id = -1;
  std::string class_name;
};

ModelManifest load_manifest(const std::filesystem::path& path);
void validate_model_checksum(const std::filesystem::path& model_path,
                             const ModelManifest& manifest);
PreprocessedFrame preprocess_bgr(const cv::Mat& frame,
                                 const ModelManifest& manifest);
std::vector<Detection> decode_end2end(
    const float* output, std::size_t detection_count,
    const LetterboxTransform& transform, const ModelManifest& manifest);

}  // namespace kitchenguard
