#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

#include <opencv2/core.hpp>

#include "preprocessing.hpp"

int main() {
  kitchenguard::ModelManifest manifest;
  manifest.input_width = 640;
  manifest.input_height = 640;
  manifest.padding_color = {114, 114, 114};
  manifest.confidence_threshold = 0.25F;
  manifest.classes = {"hand", "utensil", "food_container"};

  const cv::Mat frame(100, 200, CV_8UC3, cv::Scalar(10, 20, 30));
  const auto prepared = kitchenguard::preprocess_bgr(frame, manifest);
  assert(prepared.tensor.dims == 4);
  assert(prepared.tensor.size[0] == 1);
  assert(prepared.tensor.size[1] == 3);
  assert(prepared.tensor.size[2] == 640);
  assert(prepared.tensor.size[3] == 640);
  assert(std::fabs(prepared.transform.scale - 3.2F) < 1e-6F);
  assert(prepared.transform.pad_left == 0);
  assert(prepared.transform.pad_top == 160);
  const float* tensor = prepared.tensor.ptr<float>();
  const std::size_t plane = 640U * 640U;
  const std::size_t padded_pixel = 0;
  const std::size_t image_pixel = 160U * 640U;
  assert(std::fabs(tensor[padded_pixel] - 114.0F / 255.0F) < 1e-6F);
  assert(std::fabs(tensor[image_pixel] - 30.0F / 255.0F) < 1e-6F);
  assert(std::fabs(tensor[plane + image_pixel] - 20.0F / 255.0F) < 1e-6F);
  assert(std::fabs(tensor[2U * plane + image_pixel] - 10.0F / 255.0F) <
         1e-6F);

  const std::vector<float> output{
      160.0F, 192.0F, 480.0F, 448.0F, 0.9F, 1.0F,
      0.0F,   0.0F,   0.0F,   0.0F,   0.1F, 0.0F,
  };
  const auto detections = kitchenguard::decode_end2end(
      output.data(), 2, prepared.transform, manifest);
  assert(detections.size() == 1);
  assert(detections[0].class_name == "utensil");
  assert(detections[0].box.x == 50);
  assert(detections[0].box.y == 10);
  assert(detections[0].box.width == 100);
  assert(detections[0].box.height == 80);

  std::cout << "preprocessing tests passed\n";
  return 0;
}
