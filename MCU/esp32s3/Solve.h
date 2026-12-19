// 线性方程组与带约束最小二乘求解接口。

#ifndef SOLVE_H_
#define SOLVE_H_

#include "Matrix.h"

// 使用列主元高斯消元法求解线性方程组 A * X = B。
//
// 参数：
//   A：n x n 系数矩阵。
//   B：n x 1 右端矩阵。
//
// 返回值：
//   成功时返回 n x 1 解矩阵；维度不匹配或矩阵奇异时返回空矩阵。
Matrix solve(const Matrix& A, const Matrix& B);

// 求解带上下界约束的线性最小二乘问题：
//     min || S * x - A ||_2^2,  lower <= x[j] <= upper
//
// 参数：
//   S：rows x cols 系数矩阵。
//   A：rows x 1 观测矩阵。
//   lower：所有变量的下界。
//   upper：所有变量的上界。
//
// 返回值：
//   成功时返回 cols x 1 解矩阵；参数非法时返回空矩阵。
Matrix solve_bounded_least_squares(
    const Matrix& S,
    const Matrix& A,
    double lower,
    double upper);

#endif  // SOLVE_H_
