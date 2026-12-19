// MCU（ESP32-S3 / Arduino）端的气体浓度反演算法接口。
//
// 本模块移植自 algorithm2.py 中的 GasConcentrationAlgorithm2。与 Python 实现
// 的对应关系如下：
//   - 灵敏度矩阵 S（12 个通道 × 5 种气体）不再硬编码，而是通过
//     Matrix::readFromTxt() 从 S.txt 文件读取；
//   - 参考光平均光强 mean_intensity、传感器增益 gain 以及各通道积分时间
//     均硬编码在 GasConcentrationAlgorithm.cpp 中，可直接手工修改；
//   - 传感器响应函数不再使用固定的参考系数，而是在运行时根据 TCS3448
//     各通道的高斯响应模型动态计算，并据此得到各通道参考输出 Y0；
//   - 算法运行时的输入只有 12 个通道的传感器输出 sensor_output；
//   - 吸光度按照 Beer-Lambert 定律计算：
//         A_i = -ln(Y_i / Y0_i)
//   - 浓度通过带上下界约束的线性最小二乘法求解：
//         min || S * c - A ||_2^2,  lower <= c <= upper。
//
// S 矩阵的通道行顺序与原 Python 代码中 sensor.channel_ranges 的顺序一致：
//   F1, F2, FZ, F3, F4, FY, F5, FXL, F6, F7, F8, NIR
//
// S 矩阵的气体列顺序为：
//   CO2, NO, CO, CH4, H2S

#ifndef GAS_CONCENTRATION_ALGORITHM_H_
#define GAS_CONCENTRATION_ALGORITHM_H_

#include "Matrix.h"

#define GAS_ALGORITHM_CHANNEL_COUNT 12  // 传感器通道数量。
#define GAS_ALGORITHM_GAS_COUNT 5       // 待检测气体种类数量。

// 默认的灵敏度矩阵 S 文件名，可按需在编译时通过宏覆盖。
#ifndef GAS_ALGORITHM_S_MATRIX_FILE
#define GAS_ALGORITHM_S_MATRIX_FILE "S.txt"
#endif

// 硬编码灵敏度矩阵 S 的行索引，对应传感器通道。
typedef enum {
    GAS_CHANNEL_F1 = 0,
    GAS_CHANNEL_F2 = 1,
    GAS_CHANNEL_FZ = 2,
    GAS_CHANNEL_F3 = 3,
    GAS_CHANNEL_F4 = 4,
    GAS_CHANNEL_FY = 5,
    GAS_CHANNEL_F5 = 6,
    GAS_CHANNEL_FXL = 7,
    GAS_CHANNEL_F6 = 8,
    GAS_CHANNEL_F7 = 9,
    GAS_CHANNEL_F8 = 10,
    GAS_CHANNEL_NIR = 11
} GasChannelIndex;

// 硬编码灵敏度矩阵 S 的列索引，对应待检测气体。
typedef enum {
    GAS_CO2 = 0,
    GAS_NO = 1,
    GAS_CO = 2,
    GAS_CH4 = 3,
    GAS_H2S = 4
} GasIndex;

constexpr int kChannelCount = GAS_ALGORITHM_CHANNEL_COUNT;
constexpr int kGasCount = GAS_ALGORITHM_GAS_COUNT;

const char *const kGasNames[kGasCount] = {"CO2", "NO", "CO", "CH4", "H2S"};

// 各传感器通道的固定参考输出值，按通道顺序排列。
constexpr double kReferenceOutputs[kChannelCount] = {
    1000.0,  // Channel 0
    1000.0,  // Channel 1
    1000.0,  // Channel 2
    1000.0   // Channel 3
};

// 参考光的平均光强（与 sensor_output 使用相同的光强单位）。
constexpr double kMeanIntensity = 1.0;

// 传感器增益，对应 TCS3448 模型的 sensor.gain。
constexpr double kSensorGain = 50.0;

// 各通道积分时间，单位为秒，对应 TCS3448 模型的 channel_integral_times。
// 顺序与 GAS_CHANNEL_* 一致。
constexpr double kChannelIntegralTimes[kChannelCount] = {
    0.01, 0.01, 0.01, 0.01, 0.01, 0.01,
    0.01, 0.01, 0.01, 0.01, 0.01, 0.01
};

// 各通道波长范围（nm），对应 TCS3448.load_sensor_setting() 中的 channel_ranges。
constexpr double kChannelMinWavelengths[kChannelCount] = {
    397, 414, 440, 463, 506, 550, 536, 586, 626, 677, 738, 845
};

constexpr double kChannelMaxWavelengths[kChannelCount] = {
    417, 434, 460, 483, 526, 570, 556, 606, 646, 697, 758, 865
};

// 传感器响应函数使用的完整波长采样范围（nm）
constexpr int kMinWavelength = 380;
constexpr int kMaxWavelength = 1000;
//传感器通道名称
const char *const kChannelNames[kChannelCount] = {
    "F1", "F2", "FZ", "F3", "F4", "FY",
    "F5", "FXL", "F6", "F7", "F8", "NIR"
};


// 带约束最小二乘求解器使用的浓度下界。
#ifndef GAS_ALGORITHM_CONCENTRATION_LOWER
#define GAS_ALGORITHM_CONCENTRATION_LOWER 0.0
#endif

// 带约束最小二乘求解器使用的浓度上界。
#ifndef GAS_ALGORITHM_CONCENTRATION_UPPER
#define GAS_ALGORITHM_CONCENTRATION_UPPER 1.0
#endif

// 使用 S.txt 中的灵敏度矩阵运行气体浓度反演算法。
//
// 参考光平均光强、传感器增益和各通道积分时间均在实现文件中硬编码，
// 参考输出 Y0 由动态计算的传感器响应函数得到。
//
// 参数：
//   sensor_output：12 个传感器通道的输出 Y[ch]，顺序由 GAS_CHANNEL_* 指定，
//                  每个值都必须为有限正数。
//   concentrations：输出的 5 种气体浓度（mol/L），顺序由 GAS_* 指定。
//
// 返回值：
//   成功返回 1；输入非法、S.txt 读取失败或求解失败返回 0。
int gas_algorithm_compute(
    const double sensor_output[GAS_ALGORITHM_CHANNEL_COUNT],
    double concentrations[GAS_ALGORITHM_GAS_COUNT]);

// 使用自定义灵敏度矩阵运行气体浓度反演算法。
// 可通过 Matrix::readFromTxt() 从文本文件加载 sensitivity 矩阵，其维度必须
// 为 12 x 5。其余参数和返回值与上面的重载一致。
int gas_algorithm_compute(
    const Matrix &sensitivity,
    const double sensor_output[GAS_ALGORITHM_CHANNEL_COUNT],
    double concentrations[GAS_ALGORITHM_GAS_COUNT]);

// 从指定文本文件读取灵敏度矩阵并运行气体浓度反演算法。
int gas_algorithm_compute_from_file(
    const char *s_matrix_file,
    const double sensor_output[GAS_ALGORITHM_CHANNEL_COUNT],
    double concentrations[GAS_ALGORITHM_GAS_COUNT]);

// 获取通道名称，索引越界时返回空字符串。
const char *gas_algorithm_channel_name(int channel_index);

// 获取气体名称，索引越界时返回空字符串。
const char *gas_algorithm_gas_name(int gas_index);

// 获取默认 S.txt 中加载的灵敏度矩阵 S（按行优先存储）。
// 若文件读取失败则返回 nullptr。
const double *gas_algorithm_get_sensitivity_matrix(void);

// 获取硬编码的参考光平均光强 mean_intensity。
double gas_algorithm_get_mean_intensity(void);

// 动态计算指定通道、指定波长处的传感器响应函数值 R_i(λ)。
// 参数越界时返回 0。
double gas_algorithm_sensor_response(int channel_index, int wavelength_nm);

// 获取指定通道的参考输出 Y0（无气体时传感器在硬编码参数下的输出）。
// 索引越界时返回 0。
double gas_algorithm_get_reference_output(int channel_index);

#endif // GAS_CONCENTRATION_ALGORITHM_H_
