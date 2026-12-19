#ifndef GAS_CONCENTRATION_ALGORITHM_H_
#define GAS_CONCENTRATION_ALGORITHM_H_

#include "Matrix.h"

// ============================================================
// 气体与传感器通道索引
// ============================================================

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

typedef enum {
    GAS_CO2 = 0,
    GAS_NO = 1,
    GAS_CO = 2,
    GAS_CH4 = 3,
    GAS_H2S = 4
} GasIndex;


// ============================================================
// 编译配置
// ============================================================

#ifndef GAS_ALGORITHM_CONCENTRATION_LOWER
#define GAS_ALGORITHM_CONCENTRATION_LOWER 0.0
#endif

#ifndef GAS_ALGORITHM_CONCENTRATION_UPPER
#define GAS_ALGORITHM_CONCENTRATION_UPPER 1.0
#endif


// ============================================================
// 气体浓度反演算法
// ============================================================

class GasConcentrationAlgorithm {
private:
    // ========================================================
    // 基础配置
    // ========================================================

    static constexpr int kChannelCount = 12;
    static constexpr int kGasCount = 5;

    // ========================================================
    // 气体与通道信息
    // ========================================================

    static constexpr const char *kGasNames[kGasCount] = {
        "CO2", "NO", "CO", "CH4", "H2S"
    };

    static constexpr const char *kChannelNames[kChannelCount] = {
        "F1", "F2", "FZ", "F3", "F4", "FY",
        "F5", "FXL", "F6", "F7", "F8", "NIR"
    };


    // ========================================================
    // 传感器参数
    // ========================================================
    // 传感器无气体时的参考输出：由外部配置
    static double kReferenceOutputs[kChannelCount];

    //通道最小响应波长
    static constexpr double kChannelMinWavelengths[kChannelCount] = {
        397, 414, 440, 463, 506, 550,
        536, 586, 626, 677, 738, 845
    };

    //通道最大响应波长
    static constexpr double kChannelMaxWavelengths[kChannelCount] = {
        417, 434, 460, 483, 526, 570,
        556, 606, 646, 697, 758, 865
    };


    // ========================================================
    // 光学参数
    // ========================================================
    // 平均光强：由外部配置
    static double kMeanIntensity;


    // ========================================================
    // 灵敏度矩阵
    // ========================================================
    // S矩阵：12个传感器通道，5种气体
    static constexpr double kSensitivityMatrix[kChannelCount][kGasCount] = {
        {0.0, 2.17521185e-015, 0.0, 0.0, 0.0},
        {0.0, 4.53482134e-011, 0.0, 0.0, 0.0},
        {2.64088187e-268, 2.79052611e-011, 0.0, 0.0, 0.0},
        {2.93262123e-175, 8.47213806e-011, 0.0, 0.0, 0.0},
        {9.17426858e-057, 1.15046591e-008, 0.0, 0.0, 0.0},
        {3.87304592e-010, 3.05661915e-009, 0.0, 0.0, 0.0},
        {7.78072354e-017, 2.28310893e-013, 0.0, 0.0, 0.0},
        {6.25376081e-010, 8.88283632e-013, 1.08215241e-184, 2.06875067e-304, 0.0},
        {8.10029363e-009, 2.93781663e-006, 1.96723055e-067, 8.23312108e-142, 0.0},
        {3.01642037e-014, 2.45150113e-011, 1.33651638e-008, 3.39828170e-025, 0.0},
        {7.73866921e-014, 3.64931890e-016, 9.56443443e-058, 1.19611744e-004, 0.0},
        {6.97350697e-009, 1.69256017e-017, 6.95619935e-043, 6.30914938e-002, 5.96623186e-024}
    };


    // ========================================================
    // 浓度约束
    // ========================================================
    //算法输出的最低和最高浓度
    static constexpr double kConcentrationLower =
            GAS_ALGORITHM_CONCENTRATION_LOWER;

    static constexpr double kConcentrationUpper =
            GAS_ALGORITHM_CONCENTRATION_UPPER;


    // ========================================================
    // 内部算法函数
    // ========================================================

    // 高斯传感器响应
    static double ComputeSensorResponse(int channel_index, int wavelength_nm);

    // 获取通道参考输出
    static double ComputeReferenceOutput(int channel_index);

public:
    GasConcentrationAlgorithm() {
    }

    ~GasConcentrationAlgorithm() {
    }

    // 气体浓度反演
    static int gas_algorithm_compute(const double sensor_output[12], double concentrations[5]);

    static int gas_algorithm_compute(const Matrix &sensitivity, const double sensor_output[12],
                                     double concentrations[5]);

    // 信息查询
    static const char *gas_algorithm_channel_name(int channel_index);

    static const char *gas_algorithm_gas_name(int gas_index);

    static const double *gas_algorithm_get_sensitivity_matrix(void);

    static double gas_algorithm_get_mean_intensity(void);

    static double gas_algorithm_get_reference_output(int channel_index);

    static void gas_algorithm_set_mean_intensity(double intensity);

    static void gas_algorithm_set_reference_outputs(const double reference_outputs[kChannelCount]);

    // 传感器响应计算
    static double gas_algorithm_sensor_response(
        int channel_index,
        int wavelength_nm);
};

#endif // GAS_CONCENTRATION_ALGORITHM_H_
