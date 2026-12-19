
#include <iostream>
#include <iomanip>
#include <cmath>

#include "GasConcentrationAlgorithm.h"

using namespace std;

int main() {

    // ========================================================
    // 1. 接收 Python 输入
    // ========================================================

    double mean_intensity;

    double reference_outputs[12];

    double sensor_output[12];

    double concentrations[5] = {0.0};

    // 读取平均光强
    if (!(cin >> mean_intensity)) {
        cerr << "ERROR: Invalid mean intensity" << endl;
        return 1;
    }

    // 读取12个参考输出
    for (int i = 0; i < 12; ++i) {
        if (!(cin >> reference_outputs[i])) {
            cerr << "ERROR: Invalid reference outputs" << endl;
            return 2;
        }
    }

    // 读取12个传感器通道值
    for (int i = 0; i < 12; ++i) {
        if (!(cin >> sensor_output[i])) {
            cerr << "ERROR: Invalid sensor inputs" << endl;
            return 3;
        }
    }

    // ========================================================
    // 2. 输入合法性检查
    // ========================================================

    if (!std::isfinite(mean_intensity) || mean_intensity <= 0.0) {
        cerr << "ERROR: Invalid mean intensity" << endl;
        return 4;
    }

    for (int i = 0; i < 12; ++i) {
        if (!std::isfinite(reference_outputs[i]) ||
            !std::isfinite(sensor_output[i])) {
            cerr << "ERROR: Non-finite input" << endl;
            return 5;
        }
    }

    // ========================================================
    // 3. 配置算法参数
    // ========================================================

    GasConcentrationAlgorithm::gas_algorithm_set_mean_intensity(
        mean_intensity
    );

    GasConcentrationAlgorithm::gas_algorithm_set_reference_outputs(
        reference_outputs
    );

    // ========================================================
    // 4. 执行气体浓度反演
    // ========================================================

    int result = GasConcentrationAlgorithm::gas_algorithm_compute(
        sensor_output,
        concentrations
    );

    if (result == 0) {
        cerr << "ERROR: Gas concentration computation failed"
             << endl;
        return 6;
    }

    // ========================================================
    // 5. 检查计算结果
    // ========================================================

    for (int i = 0; i < 5; ++i) {
        if (!std::isfinite(concentrations[i])) {
            cerr << "ERROR: Invalid concentration result" << endl;
            return 7;
        }
    }

    // ========================================================
    // 6. 输出结果
    // ========================================================

    cout << setprecision(17);

    for (int i = 0; i < 5; ++i) {
        if (i > 0) {
            cout << " ";
        }

        cout << concentrations[i];
    }

    cout << endl;

    return 0;
}
