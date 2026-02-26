#include "preprocessing.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <stdexcept>

#include <CommonCrypto/CommonDigest.h>
#include <opencv2/imgproc.hpp>

namespace kitchenguard {

ModelManifest load_manifest(const std::filesystem::path& path) {
  cv::FileStorage storage(path.string(),
                          cv::FileStorage::READ | cv::FileStorage::FORMAT_JSON);
  if (!storage.isOpened()) {
    throw std::runtime_error("Could not open model manifest: " + path.string());
  }
  ModelManifest manifest;
  const cv::FileNode input = storage["input"];
  input["width"] >> manifest.input_width;
  input["height"] >> manifest.input_height;
  const cv::FileNode padding = input["padding_color"];
  if (padding.size() != 3) {
    throw std::runtime_error("Manifest padding_color must contain 3 channels");
  }
  for (std::size_t index = 0; index < 3; ++index) {
    manifest.padding_color[index] = static_cast<int>(padding[index]);
  }
  storage["confidence_threshold"] >> manifest.confidence_threshold;
  storage["end2end"] >> manifest.end2end;
  storage["artifacts"]["onnx_sha256"] >> manifest.onnx_sha256;
  for (const cv::FileNode& value : storage["classes"]) {
    manifest.classes.push_back(static_cast<std::string>(value));
  }
  if (manifest.input_width <= 0 || manifest.input_height <= 0 ||
      manifest.classes.empty() || !manifest.end2end ||
      manifest.confidence_threshold < 0.0F ||
      manifest.confidence_threshold > 1.0F) {
    throw std::runtime_error("Invalid NMS-free model manifest");
  }
  if (manifest.onnx_sha256.size() != 64) {
    throw std::runtime_error("Manifest must contain an ONNX SHA-256");
  }
  return manifest;
}

void validate_model_checksum(const std::filesystem::path& model_path,
                             const ModelManifest& manifest) {
  std::ifstream input(model_path, std::ios::binary);
  if (!input) {
    throw std::runtime_error("Could not open ONNX model: " +
                             model_path.string());
  }
  CC_SHA256_CTX context;
  CC_SHA256_Init(&context);
  std::array<char, 1024 * 1024> buffer{};
  while (input) {
    input.read(buffer.data(), static_cast<std::streamsize>(buffer.size()));
    const std::streamsize count = input.gcount();
    if (count > 0) {
      CC_SHA256_Update(&context, buffer.data(),
                       static_cast<CC_LONG>(count));
    }
  }
  std::array<unsigned char, CC_SHA256_DIGEST_LENGTH> digest{};
  CC_SHA256_Final(digest.data(), &context);
  std::ostringstream measured;
  measured << std::hex << std::setfill('0');
  for (const unsigned char byte : digest) {
    measured << std::setw(2) << static_cast<int>(byte);
  }
  if (measured.str() != manifest.onnx_sha256) {
    throw std::runtime_error("ONNX model SHA-256 does not match manifest");
  }
}

PreprocessedFrame preprocess_bgr(const cv::Mat& frame,
                                 const ModelManifest& manifest) {
  if (frame.empty() || frame.type() != CV_8UC3) {
    throw std::invalid_argument("Expected a non-empty CV_8UC3 BGR frame");
  }
  const float scale =
      std::min(static_cast<float>(manifest.input_width) / frame.cols,
               static_cast<float>(manifest.input_height) / frame.rows);
  const int resized_width =
      std::max(1, static_cast<int>(std::lround(frame.cols * scale)));
  const int resized_height =
      std::max(1, static_cast<int>(std::lround(frame.rows * scale)));
  const int pad_width = manifest.input_width - resized_width;
  const int pad_height = manifest.input_height - resized_height;
  const int pad_left = pad_width / 2;
  const int pad_right = pad_width - pad_left;
  const int pad_top = pad_height / 2;
  const int pad_bottom = pad_height - pad_top;

  cv::Mat resized;
  cv::resize(frame, resized, cv::Size(resized_width, resized_height), 0.0, 0.0,
             cv::INTER_LINEAR);
  cv::Mat padded;
  cv::copyMakeBorder(
      resized, padded, pad_top, pad_bottom, pad_left, pad_right,
      cv::BORDER_CONSTANT,
      cv::Scalar(manifest.padding_color[0], manifest.padding_color[1],
                 manifest.padding_color[2]));
  const int tensor_sizes[] = {1, 3, manifest.input_height,
                              manifest.input_width};
  cv::Mat blob(4, tensor_sizes, CV_32F);
  float* red = blob.ptr<float>();
  const std::size_t plane =
      static_cast<std::size_t>(manifest.input_width) * manifest.input_height;
  float* green = red + plane;
  float* blue = green + plane;
  for (int row = 0; row < manifest.input_height; ++row) {
    const cv::Vec3b* pixels = padded.ptr<cv::Vec3b>(row);
    for (int column = 0; column < manifest.input_width; ++column) {
      const std::size_t offset =
          static_cast<std::size_t>(row) * manifest.input_width + column;
      red[offset] = static_cast<float>(pixels[column][2]) / 255.0F;
      green[offset] = static_cast<float>(pixels[column][1]) / 255.0F;
      blue[offset] = static_cast<float>(pixels[column][0]) / 255.0F;
    }
  }
  return {
      blob,
      LetterboxTransform{frame.cols, frame.rows, manifest.input_width,
                         manifest.input_height, scale, pad_left, pad_top},
  };
}

std::vector<Detection> decode_end2end(
    const float* output, const std::size_t detection_count,
    const LetterboxTransform& transform, const ModelManifest& manifest) {
  if (output == nullptr) {
    throw std::invalid_argument("Output pointer must not be null");
  }
  std::vector<Detection> detections;
  detections.reserve(detection_count);
  for (std::size_t index = 0; index < detection_count; ++index) {
    const float* row = output + index * 6;
    for (int column = 0; column < 6; ++column) {
      if (!std::isfinite(row[column])) {
        throw std::runtime_error("Model output contains non-finite values");
      }
    }
    const float confidence = row[4];
    if (confidence < manifest.confidence_threshold) {
      continue;
    }
    const int class_id = static_cast<int>(std::lround(row[5]));
    if (std::fabs(row[5] - class_id) > 1e-4F || class_id < 0 ||
        class_id >= static_cast<int>(manifest.classes.size())) {
      throw std::runtime_error("Model returned an invalid class index");
    }
    const float x_min = std::clamp(
        (row[0] - transform.pad_left) / transform.scale, 0.0F,
        static_cast<float>(transform.original_width));
    const float y_min = std::clamp(
        (row[1] - transform.pad_top) / transform.scale, 0.0F,
        static_cast<float>(transform.original_height));
    const float x_max = std::clamp(
        (row[2] - transform.pad_left) / transform.scale, 0.0F,
        static_cast<float>(transform.original_width));
    const float y_max = std::clamp(
        (row[3] - transform.pad_top) / transform.scale, 0.0F,
        static_cast<float>(transform.original_height));
    const int integer_x_min =
        std::clamp(static_cast<int>(std::floor(x_min)), 0,
                   transform.original_width - 1);
    const int integer_y_min =
        std::clamp(static_cast<int>(std::floor(y_min)), 0,
                   transform.original_height - 1);
    const int integer_x_max =
        std::clamp(static_cast<int>(std::ceil(x_max)), 0,
                   transform.original_width);
    const int integer_y_max =
        std::clamp(static_cast<int>(std::ceil(y_max)), 0,
                   transform.original_height);
    if (integer_x_max <= integer_x_min || integer_y_max <= integer_y_min) {
      continue;
    }
    detections.push_back(
        {cv::Rect(integer_x_min, integer_y_min,
                  integer_x_max - integer_x_min,
                  integer_y_max - integer_y_min),
         confidence, class_id, manifest.classes[class_id]});
  }
  return detections;
}

}  // namespace kitchenguard
