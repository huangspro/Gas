#include "GasConcentrationAlgorithm.h"
#include "Solve.h"
#include <cmath>

// 平均光强
double GasConcentrationAlgorithm::kMeanIntensity = 1.0;

// 传感器无气体时的参考输出
double GasConcentrationAlgorithm::kReferenceOutputs[
    GasConcentrationAlgorithm::kChannelCount
] = {
    1000.0, 1000.0, 1000.0, 1000.0,
    1000.0, 1000.0, 1000.0, 1000.0,
    1000.0, 1000.0, 1000.0, 1000.0
};


// 计算指定通道在指定波长下的高斯响应
double GasConcentrationAlgorithm::ComputeSensorResponse(int channel_index, int wavelength_nm) {
    if (channel_index < 0 || channel_index >= kChannelCount) return 0.0;
    const double min_wl = kChannelMinWavelengths[channel_index], max_wl = kChannelMaxWavelengths[channel_index];
    const double mu = (min_wl + max_wl) / 2.0, sigma = (max_wl - min_wl) / 6.0;
    const double delta = wavelength_nm - mu;
    return std::exp(-(delta * delta) / (2.0 * sigma * sigma));
}

// 获取指定通道的参考输出
double GasConcentrationAlgorithm::ComputeReferenceOutput(int channel_index) {
    return (channel_index >= 0 && channel_index < kChannelCount) ? kReferenceOutputs[channel_index] : 0.0;
}

// 根据传感器输出和灵敏度矩阵反演气体浓度
int GasConcentrationAlgorithm::gas_algorithm_compute(const Matrix &sensitivity,
                                                     const double sensor_output[kChannelCount],
                                                     double concentrations[kGasCount]) {
    if (!sensor_output || !concentrations || sensitivity.rows() != kChannelCount || sensitivity.cols() != kGasCount)
        return 0;
    // 初始化输出
    for (int i = 0; i < kGasCount; ++i) concentrations[i] = 0.0;

    Matrix absorbance(kChannelCount, 1), normalized_sensitivity(kChannelCount, kGasCount);
    for (int i = 0; i < kChannelCount; ++i) {
        // y是传感器在有气体时的输出，y0是传感器没有气体时的输出
        const double y = sensor_output[i], y0 = ComputeReferenceOutput(i);
        if (!std::isfinite(y) || y <= 0.0 || !std::isfinite(y0) || y0 <= 0.0) return 0;
        const double ratio = y / y0;
        if (!std::isfinite(ratio) || ratio <= 0.0) return 0;
        // 吸光度
        absorbance(i, 0) = -std::log(ratio); // Beer-Lambert 定律：A = -ln(Y/Y0)
        // 灵敏度矩阵按参考输出归一化
        for (int j = 0; j < kGasCount; ++j)
            normalized_sensitivity(i, j) = sensitivity(i, j) / y0;
    }

    // 有界线性最小二乘法反演气体浓度
    Matrix result = solve_bounded_least_squares(normalized_sensitivity, absorbance, kConcentrationLower,
                                                kConcentrationUpper);
    if (result.empty()) return 0;
    for (int i = 0; i < kGasCount; ++i) concentrations[i] = result(i, 0);
    return 1;
}

// 使用默认灵敏度矩阵执行浓度反演
int GasConcentrationAlgorithm::gas_algorithm_compute(const double sensor_output[kChannelCount],
                                                     double concentrations[kGasCount]) {
    Matrix sensitivity(kChannelCount, kGasCount);
    for (int i = 0; i < kChannelCount; ++i)
        for (int j = 0; j < kGasCount; ++j)
            sensitivity(i, j) = kSensitivityMatrix[i][j] * kMeanIntensity;

    return gas_algorithm_compute(sensitivity, sensor_output, concentrations);
}

// 获取指定传感器通道名称
const char *GasConcentrationAlgorithm::gas_algorithm_channel_name(int channel_index) {
    return (channel_index >= 0 && channel_index < kChannelCount) ? kChannelNames[channel_index] : "";
}

// 获取指定气体名称
const char *GasConcentrationAlgorithm::gas_algorithm_gas_name(int gas_index) {
    return (gas_index >= 0 && gas_index < kGasCount) ? kGasNames[gas_index] : "";
}

// 获取默认灵敏度矩阵的数据指针
const double *GasConcentrationAlgorithm::gas_algorithm_get_sensitivity_matrix(void) {
    return &kSensitivityMatrix[0][0];
}

// 获取平均光谱强度
double GasConcentrationAlgorithm::gas_algorithm_get_mean_intensity(void) {
    return kMeanIntensity;
}

// 获取指定通道的参考输出值
double GasConcentrationAlgorithm::gas_algorithm_get_reference_output(int channel_index) {
    return ComputeReferenceOutput(channel_index);
}

// 获取指定通道在指定波长下的响应值
double GasConcentrationAlgorithm::gas_algorithm_sensor_response(int channel_index, int wavelength_nm) {
    return ComputeSensorResponse(channel_index, wavelength_nm);
}

void GasConcentrationAlgorithm::gas_algorithm_set_mean_intensity(
    double intensity) {
    kMeanIntensity = intensity;
}

void GasConcentrationAlgorithm::gas_algorithm_set_reference_outputs(const double reference_outputs[kChannelCount]) {
    for (int i = 0; i < kChannelCount; ++i) {
        kReferenceOutputs[i] = reference_outputs[i];
    }
}
