#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <sys/resource.h>
#include <utility>
#include <vector>

#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include "detector.hpp"
#include "preprocessing.hpp"

namespace {
using Clock = std::chrono::steady_clock;

struct Arguments {
  std::filesystem::path model;
  std::filesystem::path manifest;
  std::filesystem::path input;
  std::filesystem::path output;
  std::size_t frames = 0;
  std::size_t warmup_frames = 0;
  std::size_t runs = 1;
};

Arguments parse_arguments(const int argc, char** argv) {
  Arguments result;
  for (int index = 1; index + 1 < argc; index += 2) {
    const std::string name = argv[index];
    const std::string value = argv[index + 1];
    if (name == "--model") result.model = value;
    else if (name == "--manifest") result.manifest = value;
    else if (name == "--input") result.input = value;
    else if (name == "--output") result.output = value;
    else if (name == "--frames") result.frames = std::stoul(value);
    else if (name == "--warmup-frames")
      result.warmup_frames = std::stoul(value);
    else if (name == "--runs") result.runs = std::stoul(value);
    else throw std::invalid_argument("Unknown argument: " + name);
  }
  if (result.model.empty() || result.manifest.empty() || result.input.empty() ||
      result.output.empty()) {
    throw std::invalid_argument(
        "Usage: kg_onnx_runner --model MODEL --manifest MANIFEST "
        "--input VIDEO --output DIRECTORY [--frames 500] "
        "[--warmup-frames 30] [--runs 5]");
  }
  if (result.runs == 0) {
    throw std::invalid_argument("--runs must be positive");
  }
  return result;
}

double percentile(std::vector<double> values, const double fraction) {
  std::sort(values.begin(), values.end());
  const std::size_t index = std::min(
      values.size() - 1,
      static_cast<std::size_t>(std::lround(fraction * (values.size() - 1))));
  return values[index];
}

void write_metric(std::ofstream& output, const std::string& name,
                  const std::vector<double>& values, const bool comma) {
  const double mean =
      std::accumulate(values.begin(), values.end(), 0.0) / values.size();
  output << "    \"" << name << "\": {\"mean_ms\": " << mean
         << ", \"p50_ms\": " << percentile(values, 0.5)
         << ", \"p95_ms\": " << percentile(values, 0.95) << "}"
         << (comma ? "," : "") << "\n";
}

void write_values(std::ofstream& output, const std::string& name,
                  const std::vector<double>& values, const bool comma) {
  output << "        \"" << name << "\":[";
  for (std::size_t index = 0; index < values.size(); ++index) {
    if (index > 0) output << ",";
    output << values[index];
  }
  output << "]" << (comma ? "," : "") << "\n";
}

std::uint64_t peak_resident_memory_bytes() {
  rusage usage{};
  if (getrusage(RUSAGE_SELF, &usage) != 0) return 0;
#if defined(__APPLE__)
  return static_cast<std::uint64_t>(usage.ru_maxrss);
#else
  return static_cast<std::uint64_t>(usage.ru_maxrss) * 1024;
#endif
}

struct RunMeasurements {
  std::vector<double> preprocessing;
  std::vector<double> inference;
  std::vector<double> postprocessing;
  std::vector<double> decode;
  std::vector<double> detector;
  std::vector<double> end_to_end;
  std::size_t detections = 0;
  double elapsed_s = 0.0;
  std::uint64_t peak_rss_bytes = 0;
};

}  // namespace

int main(int argc, char** argv) {
  try {
    const Arguments args = parse_arguments(argc, argv);
    const kitchenguard::ModelManifest manifest =
        kitchenguard::load_manifest(args.manifest);
    kitchenguard::validate_model_checksum(args.model, manifest);
    kitchenguard::OnnxDetector detector(args.model, manifest);
    cv::VideoCapture metadata_capture(args.input.string());
    if (!metadata_capture.isOpened()) {
      throw std::runtime_error("Could not open input video");
    }
    const double fps = metadata_capture.get(cv::CAP_PROP_FPS);
    const int width =
        static_cast<int>(metadata_capture.get(cv::CAP_PROP_FRAME_WIDTH));
    const int height =
        static_cast<int>(metadata_capture.get(cv::CAP_PROP_FRAME_HEIGHT));
    metadata_capture.release();
    if (fps <= 0.0 || width <= 0 || height <= 0) {
      throw std::runtime_error("Input video reported invalid metadata");
    }

    if (args.warmup_frames > 0) {
      cv::VideoCapture warmup(args.input.string());
      cv::Mat warmup_frame;
      std::size_t warmed = 0;
      while (warmed < args.warmup_frames && warmup.read(warmup_frame)) {
        detector.detect(warmup_frame);
        ++warmed;
      }
      if (warmed != args.warmup_frames) {
        throw std::runtime_error("Input video is shorter than --warmup-frames");
      }
    }

    std::filesystem::create_directories(args.output);
    cv::VideoWriter writer(
        (args.output / "annotated.mp4").string(),
        cv::VideoWriter::fourcc('m', 'p', '4', 'v'), fps,
        cv::Size(width, height));
    if (!writer.isOpened()) {
      throw std::runtime_error("Could not open output video writer");
    }
    std::ofstream detections_output(args.output / "detections.jsonl");
    std::vector<RunMeasurements> measured_runs;
    measured_runs.reserve(args.runs);
    for (std::size_t run_index = 0; run_index < args.runs; ++run_index) {
      cv::VideoCapture capture(args.input.string());
      if (!capture.isOpened()) {
        throw std::runtime_error("Could not reopen input video");
      }
      RunMeasurements measured;
      const auto run_start = Clock::now();
      std::size_t frame_index = 0;
      cv::Mat frame;
      while (args.frames == 0 || frame_index < args.frames) {
        const auto decode_start = Clock::now();
        const bool readable = capture.read(frame);
        const auto decode_finish = Clock::now();
        if (!readable) break;
        const auto detector_start = Clock::now();
        const std::vector<kitchenguard::Detection> detections =
            detector.detect(frame);
        const auto detector_finish = Clock::now();
        const double decode_ms = std::chrono::duration<double, std::milli>(
                                     decode_finish - decode_start)
                                     .count();
        const double detector_ms =
            std::chrono::duration<double, std::milli>(detector_finish -
                                                      detector_start)
                .count();
        const auto& timings = detector.last_timings();
        measured.preprocessing.push_back(timings.preprocess_ms);
        measured.inference.push_back(timings.inference_ms);
        measured.postprocessing.push_back(timings.postprocess_ms);
        measured.decode.push_back(decode_ms);
        measured.detector.push_back(detector_ms);
        measured.end_to_end.push_back(decode_ms + detector_ms);
        measured.detections += detections.size();
        measured.peak_rss_bytes =
            std::max(measured.peak_rss_bytes, peak_resident_memory_bytes());

        if (run_index == 0) {
          cv::Mat annotated = frame.clone();
          detections_output << "{\"frame_index\":" << frame_index
                            << ",\"timestamp_s\":" << std::fixed
                            << std::setprecision(8) << frame_index / fps
                            << ",\"detections\":[";
          for (std::size_t index = 0; index < detections.size(); ++index) {
            const auto& detection = detections[index];
            cv::rectangle(annotated, detection.box, cv::Scalar(0, 220, 100),
                          2);
            cv::putText(annotated,
                        detection.class_name + " " +
                            std::to_string(detection.confidence),
                        cv::Point(detection.box.x,
                                  std::max(18, detection.box.y - 7)),
                        cv::FONT_HERSHEY_SIMPLEX, 0.48,
                        cv::Scalar(0, 220, 100), 2, cv::LINE_AA);
            if (index > 0) detections_output << ",";
            detections_output
                << "{\"class_name\":\"" << detection.class_name
                << "\",\"class_id\":" << detection.class_id
                << ",\"confidence\":" << detection.confidence << ",\"box\":["
                << detection.box.x << "," << detection.box.y << ","
                << detection.box.x + detection.box.width << ","
                << detection.box.y + detection.box.height << "]}";
          }
          detections_output << "]}\n";
          writer.write(annotated);
        }
        ++frame_index;
      }
      measured.elapsed_s =
          std::chrono::duration<double>(Clock::now() - run_start).count();
      if (measured.end_to_end.empty()) {
        throw std::runtime_error("Input video contained no readable frames");
      }
      if (args.frames > 0 && measured.end_to_end.size() != args.frames) {
        throw std::runtime_error("Input video is shorter than --frames");
      }
      measured_runs.push_back(std::move(measured));
    }

    std::ofstream summary(args.output / "timings.json");
    summary << std::fixed << std::setprecision(6);
    summary << "{\n  \"runtime\":\"cpp_onnxruntime_cpu\",\n"
            << "  \"frames_per_run\":"
            << measured_runs.front().end_to_end.size() << ",\n"
            << "  \"warmup_frames\":" << args.warmup_frames << ",\n"
            << "  \"measured_runs\":" << args.runs << ",\n"
            << "  \"timing\": {\n";
    std::vector<double> all_preprocessing;
    std::vector<double> all_inference;
    std::vector<double> all_postprocessing;
    std::vector<double> all_decode;
    std::vector<double> all_detector;
    std::vector<double> all_end_to_end;
    for (const auto& measured : measured_runs) {
      all_preprocessing.insert(all_preprocessing.end(),
                               measured.preprocessing.begin(),
                               measured.preprocessing.end());
      all_inference.insert(all_inference.end(), measured.inference.begin(),
                           measured.inference.end());
      all_postprocessing.insert(all_postprocessing.end(),
                                measured.postprocessing.begin(),
                                measured.postprocessing.end());
      all_decode.insert(all_decode.end(), measured.decode.begin(),
                        measured.decode.end());
      all_detector.insert(all_detector.end(), measured.detector.begin(),
                          measured.detector.end());
      all_end_to_end.insert(all_end_to_end.end(), measured.end_to_end.begin(),
                            measured.end_to_end.end());
    }
    write_metric(summary, "preprocess", all_preprocessing, true);
    write_metric(summary, "inference", all_inference, true);
    write_metric(summary, "postprocess", all_postprocessing, true);
    write_metric(summary, "decode", all_decode, true);
    write_metric(summary, "detector", all_detector, true);
    write_metric(summary, "end_to_end", all_end_to_end, false);
    summary << "  },\n  \"runs\":[\n";
    for (std::size_t index = 0; index < measured_runs.size(); ++index) {
      const auto& measured = measured_runs[index];
      summary << "    {\n"
              << "      \"run_index\":" << index << ",\n"
              << "      \"frames\":" << measured.end_to_end.size() << ",\n"
              << "      \"detections\":" << measured.detections << ",\n"
              << "      \"elapsed_s\":" << measured.elapsed_s << ",\n"
              << "      \"fps\":"
              << measured.end_to_end.size() / measured.elapsed_s << ",\n"
              << "      \"peak_rss_bytes\":" << measured.peak_rss_bytes
              << ",\n"
              << "      \"raw\":{\n";
      write_values(summary, "preprocess_ms", measured.preprocessing, true);
      write_values(summary, "inference_ms", measured.inference, true);
      write_values(summary, "postprocess_ms", measured.postprocessing, true);
      write_values(summary, "decode_ms", measured.decode, true);
      write_values(summary, "detector_ms", measured.detector, true);
      write_values(summary, "end_to_end_ms", measured.end_to_end, false);
      summary << "      }\n    }"
              << (index + 1 < measured_runs.size() ? "," : "") << "\n";
    }
    summary << "  ]\n}\n";
    std::cout << "cpp_onnx_run_complete frames="
              << measured_runs.front().end_to_end.size()
              << " runs=" << measured_runs.size()
              << " output=" << args.output << "\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << "\n";
    return 1;
  }
}
