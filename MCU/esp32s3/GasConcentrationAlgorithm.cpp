#include "GasConcentrationAlgorithm.h"

#include <cmath>
#include <string>

#ifdef __linux__
#include <unistd.h>
#endif

#include "Solve.h"

namespace {
    // 计算指定通道在指定波长下的高斯响应值。
    double ComputeSensorResponse(int channel_index, int wavelength_nm) {
        if (channel_index < 0 || channel_index >= kChannelCount) return 0.0;

        const double min_wl = kChannelMinWavelengths[channel_index];
        const double max_wl = kChannelMaxWavelengths[channel_index];
        const double mu = (min_wl + max_wl) / 2.0;
        const double sigma = (max_wl - min_wl) / 6.0;
        const double delta = wavelength_nm - mu;

        return std::exp(-(delta * delta) / (2.0 * sigma * sigma));
    }

    // 直接获取指定通道的固定参考输出。
    double ComputeReferenceOutput(int channel_index) {
        if (channel_index < 0 || channel_index >= kChannelCount) return 0.0;

        return kReferenceOutputs[channel_index];
    }

    // 读取灵敏度矩阵，Linux 下额外支持可执行文件所在目录。
    bool ReadSensitivityMatrix(const char *filename, Matrix *matrix) {
        if (!filename || !matrix) return false;

        // 优先读取传入的文件路径。
        if (matrix->readFromTxt(filename)) return true;

#ifdef __linux__
        if (filename[0] == '/') return false;

        char exe_path[1024];
        const ssize_t len = readlink("/proc/self/exe", exe_path, sizeof(exe_path) - 1);
        if (len <= 0) return false;

        exe_path[len] = '\0';

        // 将相对路径转换为可执行文件所在目录下的路径。
        std::string path(exe_path);
        const size_t pos = path.find_last_of('/');
        if (pos == std::string::npos) return false;

        path.resize(pos + 1);
        path += filename;

        return matrix->readFromTxt(path.c_str());
#else
        return false;
#endif
    }

    // 获取默认灵敏度矩阵，避免每次计算都重复读取文件。
    const Matrix &DefaultSensitivityMatrix() {
        static Matrix matrix;
        static bool loaded = false;

        if (!loaded) {
            loaded = true;
            ReadSensitivityMatrix(GAS_ALGORITHM_S_MATRIX_FILE, &matrix);
        }

        return matrix;
    }
} // namespace

// 使用默认灵敏度矩阵执行气体浓度反演。
int gas_algorithm_compute(
    const double sensor_output[kChannelCount],
    double concentrations[kGasCount]) {
    return gas_algorithm_compute(DefaultSensitivityMatrix(),
                                 sensor_output, concentrations);
}

// 根据传感器输出和灵敏度矩阵计算各气体浓度。
int gas_algorithm_compute(
    const Matrix &sensitivity,
    const double sensor_output[kChannelCount],
    double concentrations[kGasCount]) {
    if (!sensor_output || !concentrations ||
        sensitivity.rows() != kChannelCount ||
        sensitivity.cols() != kGasCount) {
        return 0;
    }

    // 初始化浓度输出，防止失败时保留旧数据。
    for (int i = 0; i < kGasCount; ++i) {
        concentrations[i] = 0.0;
    }

    Matrix absorbance(kChannelCount, 1);

    // 根据参考输出计算各通道的吸光度。
    for (int i = 0; i < kChannelCount; ++i) {
        const double y = sensor_output[i];
        const double y0 = ComputeReferenceOutput(i);

        if (!std::isfinite(y) || y <= 0.0 ||
            !std::isfinite(y0) || y0 <= 0.0) {
            return 0;
        }

        const double ratio = y / y0;

        if (!std::isfinite(ratio) || ratio <= 0.0) return 0;

        // 使用朗伯-比尔定律计算吸光度。
        absorbance(i, 0) = -std::log(ratio);
    }

    // 使用有界最小二乘法反演气体浓度。
    Matrix result = solve_bounded_least_squares(
        sensitivity,
        absorbance,
        GAS_ALGORITHM_CONCENTRATION_LOWER,
        GAS_ALGORITHM_CONCENTRATION_UPPER
    );

    if (result.empty()) return 0;

    // 将求解结果复制到输出数组。
    for (int i = 0; i < kGasCount; ++i) {
        concentrations[i] = result(i, 0);
    }

    return 1;
}

// 从指定文件加载灵敏度矩阵并执行浓度反演。
int gas_algorithm_compute_from_file(
    const char *s_matrix_file,
    const double sensor_output[kChannelCount],
    double concentrations[kGasCount]) {
    Matrix sensitivity;

    if (!ReadSensitivityMatrix(s_matrix_file, &sensitivity)) return 0;

    return gas_algorithm_compute(sensitivity, sensor_output, concentrations);
}

// 获取指定传感器通道名称。
const char *gas_algorithm_channel_name(int channel_index) {
    return (channel_index >= 0 && channel_index < kChannelCount)
               ? kChannelNames[channel_index]
               : "";
}

// 获取指定气体名称。
const char *gas_algorithm_gas_name(int gas_index) {
    return (gas_index >= 0 && gas_index < kGasCount)
               ? kGasNames[gas_index]
               : "";
}

// 获取默认灵敏度矩阵的数据指针。
const double *gas_algorithm_get_sensitivity_matrix(void) {
    const Matrix &matrix = DefaultSensitivityMatrix();
    return matrix.empty() ? nullptr : matrix.data().data();
}

// 获取平均光谱强度。
double gas_algorithm_get_mean_intensity(void) {
    return kMeanIntensity;
}

// 获取指定通道在指定波长下的响应值。
double gas_algorithm_sensor_response(int channel_index, int wavelength_nm) {
    return ComputeSensorResponse(channel_index, wavelength_nm);
}

// 获取指定通道的参考输出值。
double gas_algorithm_get_reference_output(int channel_index) {
    return ComputeReferenceOutput(channel_index);
}
