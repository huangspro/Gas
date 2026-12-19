// 轻量级稠密矩阵类实现。

#include "Matrix.h"

#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

namespace {
    // 解析一行文本中的全部数值，非数值字符会被跳过。
    void ParseNumbers(const std::string &line, std::vector<double> *values) {
        const char *p = line.c_str();
        while (*p != '\0') {
            char *end = nullptr;
            double value = std::strtod(p, &end);
            if (end == p) {
                ++p;
                continue;
            }
            values->push_back(value);
            p = end;
        }
    }
} // namespace

Matrix::Matrix(int rows, int cols, double value) {
    if (rows <= 0 || cols <= 0) return;
    rows_ = rows;
    cols_ = cols;
    data_.assign(static_cast<size_t>(rows) * static_cast<size_t>(cols), value);
}

Matrix::Matrix(int rows, int cols, const double *values) {
    if (rows <= 0 || cols <= 0 || values == nullptr) return;
    rows_ = rows;
    cols_ = cols;
    size_t count = static_cast<size_t>(rows) * static_cast<size_t>(cols);
    data_.assign(values, values + count);
}

double &Matrix::operator()(int row, int col) {
    return data_[static_cast<size_t>(row) * static_cast<size_t>(cols_) +
                 static_cast<size_t>(col)];
}

double Matrix::operator()(int row, int col) const {
    return data_[static_cast<size_t>(row) * static_cast<size_t>(cols_) +
                 static_cast<size_t>(col)];
}

Matrix Matrix::transpose() const {
    if (empty()) return Matrix();
    Matrix result(cols_, rows_);
    for (int i = 0; i < rows_; ++i) {
        for (int j = 0; j < cols_; ++j) {
            result(j, i) = (*this)(i, j);
        }
    }
    return result;
}

Matrix Matrix::operator+(const Matrix &other) const {
    if (rows_ != other.rows_ || cols_ != other.cols_) return Matrix();
    Matrix result(rows_, cols_);
    for (size_t i = 0; i < data_.size(); ++i) {
        result.data_[i] = data_[i] + other.data_[i];
    }
    return result;
}

Matrix Matrix::operator-(const Matrix &other) const {
    if (rows_ != other.rows_ || cols_ != other.cols_) return Matrix();
    Matrix result(rows_, cols_);
    for (size_t i = 0; i < data_.size(); ++i) {
        result.data_[i] = data_[i] - other.data_[i];
    }
    return result;
}

Matrix Matrix::operator*(const Matrix &other) const {
    if (empty() || other.empty() || cols_ != other.rows_) return Matrix();
    Matrix result(rows_, other.cols_);
    for (int i = 0; i < rows_; ++i) {
        for (int k = 0; k < cols_; ++k) {
            double lhs = (*this)(i, k);
            for (int j = 0; j < other.cols_; ++j) {
                result(i, j) += lhs * other(k, j);
            }
        }
    }
    return result;
}

Matrix Matrix::operator*(double scalar) const {
    if (empty()) return Matrix();
    Matrix result = *this;
    for (double &value: result.data_) value *= scalar;
    return result;
}

bool Matrix::readFromTxt(const char *filename) {
    if (filename == nullptr) return false;

    FILE *file = std::fopen(filename, "r");
    if (file == nullptr) return false;

    std::vector<std::vector<double> > lines;
    char buffer[1024];

    while (std::fgets(buffer, sizeof(buffer), file) != nullptr) {
        char *comment = std::strchr(buffer, '#');
        if (comment != nullptr) *comment = '\0';

        bool has_data = false;
        for (const char *p = buffer; *p != '\0'; ++p) {
            if (!std::isspace(static_cast<unsigned char>(*p))) {
                has_data = true;
                break;
            }
        }
        if (!has_data) continue;

        std::vector<double> values;
        ParseNumbers(buffer, &values);
        if (!values.empty()) lines.push_back(std::move(values));
    }
    std::fclose(file);

    if (lines.empty()) return false;

    int header_rows = 0;
    int header_cols = 0;
    bool has_header = false;

    if (lines[0].size() == 2) {
        double r = lines[0][0];
        double c = lines[0][1];
        if (r > 0.0 && c > 0.0 && r == std::floor(r) && c == std::floor(c)) {
            header_rows = static_cast<int>(r);
            header_cols = static_cast<int>(c);
            size_t element_count = 0;
            for (size_t i = 1; i < lines.size(); ++i) {
                element_count += lines[i].size();
            }
            if (element_count == static_cast<size_t>(header_rows) *
                static_cast<size_t>(header_cols)) {
                has_header = true;
            }
        }
    }

    std::vector<double> new_data;
    int new_rows = 0;
    int new_cols = 0;

    if (has_header) {
        new_rows = header_rows;
        new_cols = header_cols;
        new_data.reserve(static_cast<size_t>(new_rows) * static_cast<size_t>(new_cols));
        for (size_t i = 1; i < lines.size(); ++i) {
            for (double value: lines[i]) new_data.push_back(value);
        }
    } else {
        new_rows = static_cast<int>(lines.size());
        new_cols = static_cast<int>(lines[0].size());
        if (new_cols <= 0) return false;
        new_data.reserve(static_cast<size_t>(new_rows) * static_cast<size_t>(new_cols));
        for (const auto &row: lines) {
            if (static_cast<int>(row.size()) != new_cols) return false;
            for (double value: row) new_data.push_back(value);
        }
    }

    if (new_rows <= 0 || new_cols <= 0 ||
        new_data.size() !=
        static_cast<size_t>(new_rows) * static_cast<size_t>(new_cols)) {
        return false;
    }

    rows_ = new_rows;
    cols_ = new_cols;
    data_ = std::move(new_data);
    return true;
}

bool Matrix::writeToTxt(const char *filename) const {
    if (filename == nullptr) return false;

    FILE *file = std::fopen(filename, "w");
    if (file == nullptr) return false;

    std::fprintf(file, "%d %d\n", rows_, cols_);
    for (int i = 0; i < rows_; ++i) {
        for (int j = 0; j < cols_; ++j) {
            if (j > 0) std::fprintf(file, " ");
            std::fprintf(file, "%.17g", (*this)(i, j));
        }
        std::fprintf(file, "\n");
    }

    std::fclose(file);
    return true;
}

void Matrix::print() const {
    if (empty()) {
        std::printf("(empty)\n");
        return;
    }
    for (int i = 0; i < rows_; ++i) {
        for (int j = 0; j < cols_; ++j) {
            std::printf("%12.6g", (*this)(i, j));
        }
        std::printf("\n");
    }
}
