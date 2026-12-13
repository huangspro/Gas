import numpy as np

from domain.experiment_object import Light, Gas


def least_squares(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """使用最小二乘法求解线性方程组。

    求解以下优化问题：
        min ||X @ solution - Y||_2^2

    Args:
        X: 系数矩阵，形状为 (m, n)，m 为方程数量，
            n 为未知数数量。
        Y: 观测值矩阵，形状为 (m,) 或 (m, k)。

    Returns:
        np.ndarray: 最小二乘解，形状为 (n,) 或 (n, k)。

    Raises:
        ValueError: 当 X 和 Y 的维度不匹配或输入维度不合法时。

    Examples:
        >>> X = np.array([
        ...     [1, 2],
        ...     [2, 1],
        ...     [3, 4],
        ...     [4, 3]
        ... ])
        >>> Y = np.array([5, 4, 11, 10])
        >>> solution = least_squares(X, Y)
        >>> print(solution)
        [1. 2.]
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)

    if X.ndim != 2:
        raise ValueError("X 必须是二维矩阵")

    if Y.ndim not in (1, 2):
        raise ValueError("Y 必须是一维或二维数组")

    if X.shape[0] != Y.shape[0]:
        raise ValueError("X 和 Y 的行数必须一致")

    solution, _, _, _ = np.linalg.lstsq(X, Y, rcond=None)

    return solution
