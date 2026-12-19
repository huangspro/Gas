// 命令行气体浓度反演程序，用于配合 Python CAlgorithm 接口评估算法。
//
// 输入（标准输入，空白分隔的键值对，顺序任意）：
//   F1 <value> F2 <value> ... NIR <value>
// 也支持纯数字格式：
//   <F1> <F2> ... <NIR>  （共 12 个数）
//
// 参考光平均光强 mean_intensity、传感器增益和各通道积分时间均硬编码在
// GasConcentrationAlgorithm.cpp 中，无需通过标准输入传入。
// 灵敏度矩阵 S 从 S.txt 读取。
//
// 输出（标准输出，气体名称与浓度成对出现）：
//   CO2 <value> NO <value> CO <value> CH4 <value> H2S <value>

#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <string>
#include <vector>

#include "GasConcentrationAlgorithm.h"

namespace {

std::string ToLower(const std::string& text) {
  std::string result = text;
  for (char& ch : result) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  return result;
}

bool ParseDouble(const std::string& token, double* value) {
  if (token.empty()) return false;
  char* end = nullptr;
  double parsed = std::strtod(token.c_str(), &end);
  if (end == token.c_str() || *end != '\0') return false;
  *value = parsed;
  return true;
}

int ChannelIndexFromName(const std::string& name) {
  static const char* const kNames[GAS_ALGORITHM_CHANNEL_COUNT] = {
      "f1", "f2", "fz", "f3", "f4", "fy",
      "f5", "fxl", "f6", "f7", "f8", "nir"};
  for (int i = 0; i < GAS_ALGORITHM_CHANNEL_COUNT; ++i) {
    if (name == kNames[i]) return i;
  }
  return -1;
}

void PrintUsage() {
  std::fprintf(
      stderr,
      "Usage: gas_algorithm [F1 <v> ... NIR <v>]\n");
}

}  // namespace

int main() {
  std::vector<std::string> tokens;
  std::string token;
  while (std::cin >> token) tokens.push_back(token);

  if (tokens.empty()) {
    PrintUsage();
    return 1;
  }

  double sensor_output[GAS_ALGORITHM_CHANNEL_COUNT] = {0.0};
  bool has_channel[GAS_ALGORITHM_CHANNEL_COUNT] = {false};

  // 如果全部 token 都是数字且数量为 12，则按纯数字格式解析。
  bool all_numeric = true;
  std::vector<double> numbers;
  if (tokens.size() == GAS_ALGORITHM_CHANNEL_COUNT) {
    for (const std::string& item : tokens) {
      double value = 0.0;
      if (!ParseDouble(item, &value)) {
        all_numeric = false;
        break;
      }
      numbers.push_back(value);
    }
  } else {
    all_numeric = false;
  }

  if (all_numeric) {
    for (int i = 0; i < GAS_ALGORITHM_CHANNEL_COUNT; ++i) {
      sensor_output[i] = numbers[i];
      has_channel[i] = true;
    }
  } else {
    // 解析键值对格式，与 Python CAlgorithm 的输入格式一致。
    if (tokens.size() % 2 != 0) {
      PrintUsage();
      return 1;
    }
    for (size_t i = 0; i < tokens.size(); i += 2) {
      std::string key = ToLower(tokens[i]);
      double value = 0.0;
      if (!ParseDouble(tokens[i + 1], &value)) {
        std::fprintf(stderr, "Invalid value for key '%s'\n", tokens[i].c_str());
        return 1;
      }

      int channel = ChannelIndexFromName(key);
      if (channel < 0) {
        std::fprintf(stderr, "Unknown key '%s'\n", tokens[i].c_str());
        return 1;
      }
      sensor_output[channel] = value;
      has_channel[channel] = true;
    }
  }

  for (int i = 0; i < GAS_ALGORITHM_CHANNEL_COUNT; ++i) {
    if (!has_channel[i]) {
      std::fprintf(stderr, "Missing sensor channel %s\n",
                   gas_algorithm_channel_name(i));
      return 1;
    }
  }

  double concentrations[GAS_ALGORITHM_GAS_COUNT] = {0.0};
  if (!gas_algorithm_compute(sensor_output, concentrations)) {
    std::fprintf(stderr,
                 "gas_algorithm_compute failed (check sensor output and %s)\n",
                 GAS_ALGORITHM_S_MATRIX_FILE);
    return 1;
  }

  for (int i = 0; i < GAS_ALGORITHM_GAS_COUNT; ++i) {
    if (i > 0) std::printf(" ");
    std::printf("%s %.17g", gas_algorithm_gas_name(i), concentrations[i]);
  }
  std::printf("\n");
  return 0;
}
