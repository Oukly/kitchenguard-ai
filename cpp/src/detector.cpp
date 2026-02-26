#include "detector.hpp"

#include <array>
#include <chrono>
#include <stdexcept>

namespace kitchenguard {
namespace {
using Clock = std::chrono::steady_clock;

Ort::SessionOptions make_session_options() {
  Ort::SessionOptions options;
  options.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
  return options;
}

double elapsed_ms(const Clock::time_point start,
                  const Clock::time_point finish) {
  return std::chrono::duration<double, std::milli>(finish - start).count();
}
}  // namespace

OnnxDetector::OnnxDetector(const std::filesystem::path& model_path,
                           const ModelManifest& manifest)
    : manifest_(manifest),
      environment_(ORT_LOGGING_LEVEL_WARNING, "kitchenguard"),
      session_options_(make_session_options()),
      session_(environment_, model_path.c_str(), session_options_) {
  validate_model_checksum(model_path, manifest_);
  Ort::AllocatorWithDefaultOptions allocator;
  const auto input_name = session_.GetInputNameAllocated(0, allocator);
  const auto output_name = session_.GetOutputNameAllocated(0, allocator);
  input_name_ = input_name.get();
  output_name_ = output_name.get();
}

std::vector<Detection> OnnxDetector::detect(const cv::Mat& frame) {
  const auto preprocess_start = Clock::now();
  PreprocessedFrame prepared = preprocess_bgr(frame, manifest_);
  const auto inference_start = Clock::now();
  std::array<std::int64_t, 4> input_shape{
      1, 3, manifest_.input_height, manifest_.input_width};
  Ort::MemoryInfo memory =
      Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  Ort::Value input = Ort::Value::CreateTensor<float>(
      memory, prepared.tensor.ptr<float>(), prepared.tensor.total(),
      input_shape.data(), input_shape.size());
  const char* input_names[] = {input_name_.c_str()};
  const char* output_names[] = {output_name_.c_str()};
  auto outputs = session_.Run(Ort::RunOptions{nullptr}, input_names, &input, 1,
                              output_names, 1);
  const auto postprocess_start = Clock::now();
  if (outputs.size() != 1 || !outputs[0].IsTensor()) {
    throw std::runtime_error("ONNX detector returned an invalid output");
  }
  const std::vector<std::int64_t> shape =
      outputs[0].GetTensorTypeAndShapeInfo().GetShape();
  if (shape.size() != 3 || shape[0] != 1 || shape[2] != 6 ||
      shape[1] <= 0) {
    throw std::runtime_error("Expected ONNX output shape [1,N,6]");
  }
  const float* output = outputs[0].GetTensorData<float>();
  std::vector<Detection> detections =
      decode_end2end(output, static_cast<std::size_t>(shape[1]),
                     prepared.transform, manifest_);
  const auto finish = Clock::now();
  last_timings_ = {
      elapsed_ms(preprocess_start, inference_start),
      elapsed_ms(inference_start, postprocess_start),
      elapsed_ms(postprocess_start, finish),
  };
  return detections;
}

}  // namespace kitchenguard
