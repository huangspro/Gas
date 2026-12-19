// 轻量级稠密矩阵类，用于 MCU 与桌面端的小规模矩阵运算。

#ifndef MATRIX_H_
#define MATRIX_H_

#include <vector>

class Matrix {
public:
    // 构造空矩阵。
    Matrix() = default;

    // 构造 rows x cols 矩阵，所有元素初始化为 value。
    Matrix(int rows, int cols, double value = 0.0);

    // 使用长度为 rows * cols 的行优先数组构造矩阵。
    Matrix(int rows, int cols, const double *values);

    int rows() const { return rows_; }
    int cols() const { return cols_; }
    bool empty() const { return rows_ <= 0 || cols_ <= 0; }

    // 访问指定位置元素，下标从 0 开始。
    double &operator()(int row, int col);

    double operator()(int row, int col) const;

    // 获取按行优先存储的底层数据。
    std::vector<double> &data() { return data_; }
    const std::vector<double> &data() const { return data_; }

    Matrix transpose() const;

    Matrix operator+(const Matrix &other) const;

    Matrix operator-(const Matrix &other) const;

    Matrix operator*(const Matrix &other) const;

    Matrix operator*(double scalar) const;

    // 从文本文件读取矩阵。
    //
    // 支持两种格式：
    //   1. 首行是行数和列数，随后按行存放 rows * cols 个元素；
    //   2. 每行是一行矩阵元素，自动根据行数和每行元素个数确定矩阵维度。
    //
    // 空行和以 '#' 开头的注释行会被忽略，元素之间可用空格、逗号或制表符分隔。
    // 读取成功返回 true，失败时矩阵内容保持不变并返回 false。
    bool readFromTxt(const char *filename);

    // 将矩阵保存到文本文件，首行为 rows cols，随后为矩阵元素。
    bool writeToTxt(const char *filename) const;

    // 将矩阵打印到标准输出。
    void print() const;

private:
    int rows_ = 0;
    int cols_ = 0;
    std::vector<double> data_;
};

#endif // MATRIX_H_
