#pragma once

#include <filesystem>
#include <memory>
#include <vector>

#include <onnxruntime_cxx_api.h>
#include <opencv2/core.hpp>

#include "preprocessing.hpp"

namespace kitchenguard {

struct DetectionTimings {
  double preprocess_ms = 0.0;
  double inference_ms = 0.0;
  double postprocess_ms = 0.0;
};

class OnnxDetector {
 public:
  OnnxDetector(const std::filesystem::path& model_path,
               const ModelManifest& manifest);
  std::vector<Detection> detect(const cv::Mat& frame);
  const DetectionTimings& last_timings() const { return last_timings_; }

 private:
  ModelManifest manifest_;
  Ort::Env environment_;
  Ort::SessionOptions session_options_;
  Ort::Session session_;
  std::string input_name_;
  std::string output_name_;
  DetectionTimings last_timings_;
};

}  // namespace kitchenguard
