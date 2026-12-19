// 线性方程组与带约束最小二乘求解实现。

#include "Solve.h"

#include <algorithm>
#include <cmath>
#include <vector>


// 将数值限制在 [lower, upper] 区间内。
double Clamp(double value, double lower, double upper) {
    return std::max(lower, std::min(value, upper));
}

Matrix solve(const Matrix &A, const Matrix &B) {
    if (A.empty() || B.empty()) return Matrix();
    if (A.rows() != A.cols() || B.rows() != A.rows() || B.cols() != 1) {
        return Matrix();
    }

    int n = A.rows();
    Matrix M = A;
    Matrix rhs = B;

    // 带列主元的高斯消元。
    for (int k = 0; k < n; ++k) {
        int pivot = k;
        double pivot_abs = std::fabs(M(k, k));
        for (int i = k + 1; i < n; ++i) {
            double value = std::fabs(M(i, k));
            if (value > pivot_abs) {
                pivot_abs = value;
                pivot = i;
            }
        }
        if (pivot_abs < 1.0e-12) return Matrix();

        if (pivot != k) {
            for (int j = k; j < n; ++j) {
                std::swap(M(k, j), M(pivot, j));
            }
            std::swap(rhs(k, 0), rhs(pivot, 0));
        }

        for (int i = k + 1; i < n; ++i) {
            double factor = M(i, k) / M(k, k);
            M(i, k) = 0.0;
            for (int j = k + 1; j < n; ++j) {
                M(i, j) -= factor * M(k, j);
            }
            rhs(i, 0) -= factor * rhs(k, 0);
        }
    }

    // 回代求解。
    Matrix x(n, 1);
    for (int i = n - 1; i >= 0; --i) {
        double sum = rhs(i, 0);
        for (int j = i + 1; j < n; ++j) {
            sum -= M(i, j) * x(j, 0);
        }
        x(i, 0) = sum / M(i, i);
    }
    return x;
}

Matrix solve_bounded_least_squares(
    const Matrix &S,
    const Matrix &A,
    double lower,
    double upper) {
    if (S.empty() || A.empty()) return Matrix();
    if (S.rows() != A.rows() || A.cols() != 1 || lower > upper) {
        return Matrix();
    }

    int rows = S.rows();
    int cols = S.cols();
    std::vector<double> col_norm(cols, 0.0);
    double max_norm = 0.0;

    // 计算各列二范数；S 各列量级差异很大，归一化可以提高数值稳定性。
    for (int j = 0; j < cols; ++j) {
        double sum = 0.0;
        for (int i = 0; i < rows; ++i) {
            sum += S(i, j) * S(i, j);
        }
        col_norm[j] = std::sqrt(sum);
        max_norm = std::max(max_norm, col_norm[j]);
    }

    if (max_norm <= 0.0) {
        return Matrix(cols, 1, Clamp(0.0, lower, upper));
    }

    Matrix B(rows, cols);
    std::vector<int> usable(cols, 0);
    std::vector<double> zlo(cols, 0.0);
    std::vector<double> zhi(cols, 0.0);
    std::vector<double> z(cols, 0.0);

    for (int j = 0; j < cols; ++j) {
        usable[j] = col_norm[j] > max_norm * 1.0e-12;
        if (!usable[j]) continue;
        for (int i = 0; i < rows; ++i) {
            B(i, j) = S(i, j) / col_norm[j];
        }
        zlo[j] = col_norm[j] * lower;
        zhi[j] = col_norm[j] * upper;
        z[j] = Clamp(0.0, zlo[j], zhi[j]);
    }

    // 构造正规方程 G * z = rhs。
    Matrix G(cols, cols);
    std::vector<double> rhs(cols, 0.0);
    for (int a = 0; a < cols; ++a) {
        if (!usable[a]) continue;
        for (int b = 0; b < cols; ++b) {
            if (!usable[b]) continue;
            double sum = 0.0;
            for (int i = 0; i < rows; ++i) {
                sum += B(i, a) * B(i, b);
            }
            G(a, b) = sum;
        }
        double sum = 0.0;
        for (int i = 0; i < rows; ++i) {
            sum += B(i, a) * A(i, 0);
        }
        rhs[a] = sum;
    }

    // 使用坐标下降法求解带箱式约束的凸二次规划。
    const int kMaxIterations = 2000;
    for (int iter = 0; iter < kMaxIterations; ++iter) {
        bool converged = true;
        for (int j = 0; j < cols; ++j) {
            if (!usable[j] || G(j, j) <= 0.0) continue;

            double sum = rhs[j];
            for (int k = 0; k < cols; ++k) {
                if (k != j) sum -= G(j, k) * z[k];
            }
            double new_z = Clamp(sum / G(j, j), zlo[j], zhi[j]);
            if (std::fabs(new_z - z[j]) > 1.0e-12 * (col_norm[j] + 1.0e-300)) {
                converged = false;
            }
            z[j] = new_z;
        }
        if (converged) break;
    }

    Matrix x(cols, 1);
    for (int j = 0; j < cols; ++j) {
        x(j, 0) = usable[j]
                      ? Clamp(z[j] / col_norm[j], lower, upper)
                      : lower;
    }
    return x;
}
