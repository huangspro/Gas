import numpy as np

from domain.experiment_object import Light, Gas
import numpy as np
import hapi

from domain.experiment_object import Gas


import numpy as np
from scipy.optimize import nnls


def least_squares(X: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """使用非负最小二乘法求解线性方程组。

    求解以下优化问题：
        min ||X @ solution - Y||_2^2
        s.t. solution >= 0

    Args:
        X: 系数矩阵，形状为 (m, n)。
        Y: 观测值矩阵，形状为 (m,) 或 (m, k)。

    Returns:
        np.ndarray: 非负最小二乘解，形状为 (n,) 或 (n, k)。

    Raises:
        ValueError: 当 X 和 Y 的维度不匹配或输入维度不合法时。
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)

    if X.ndim != 2:
        raise ValueError("X 必须是二维矩阵")

    if Y.ndim not in (1, 2):
        raise ValueError("Y 必须是一维或二维数组")

    if X.shape[0] != Y.shape[0]:
        raise ValueError("X 和 Y 的行数必须一致")

    if X.shape[0] == 0 or X.shape[1] == 0:
        raise ValueError("X 不能为空")

    if Y.ndim == 1:
        solution, _ = nnls(X, Y)
    else:
        # 对 Y 的每一列分别求解非负最小二乘问题
        solutions = []
        for i in range(Y.shape[1]):
            solution, _ = nnls(X, Y[:, i])
            solutions.append(solution)

        solution = np.column_stack(solutions)

    return solution


AVOGADRO = 6.02214076e23


def calculate_absorption_spectrum(
    table_name: str,
    nu_min: float,
    nu_max: float,
    temperature: float = 296.0,
    pressure: float = 1.0,
    step: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """计算气体的 Voigt 吸收截面。

    Args:
        table_name: HITRAN 数据表名称。
        nu_min: 最小波数 (cm^-1)。
        nu_max: 最大波数 (cm^-1)。
        temperature: 温度 (K)。
        pressure: 压力 (atm)。
        step: 波数采样间隔 (cm^-1)。

    Returns:
        波数数组和吸收截面数组。
        吸收截面单位为 cm^2/molecule。
    """
    nu, absorption = hapi.absorptionCoefficient_Voigt(
        SourceTables=table_name,
        Environment={
            "T": temperature,
            "p": pressure,
        },
        WavenumberRange=(nu_min, nu_max),
        WavenumberStep=step,
        HITRAN_units=True,
    )

    return np.asarray(nu), np.asarray(absorption)


def absorption_to_epsilon(
    absorption: np.ndarray,
) -> np.ndarray:
    """将吸收截面转换为摩尔吸光系数。

    Args:
        absorption: 吸收截面 (cm^2/molecule)。

    Returns:
        摩尔吸光系数 (L/mol/cm)。
    """
    factor = AVOGADRO / (1000.0 * np.log(10.0))

    return np.asarray(absorption) * factor


def create_gas_from_spectrum(
    gas_name: str,
    wavenumbers: np.ndarray,
    absorption: np.ndarray,
) -> Gas:
    """根据吸收光谱创建 Gas 对象。

    Args:
        gas_name: 气体名称。
        wavenumbers: 波数数组 (cm^-1)。
        absorption: 吸收截面数组 (cm^2/molecule)。

    Returns:
        Gas 对象，epsilon 单位为 L/mol/cm。
    """
    epsilon_values = absorption_to_epsilon(absorption)

    gas = Gas(
        name=gas_name,
        concentration=0.0,
    )

    for nu, epsilon in zip(wavenumbers, epsilon_values):
        if nu <= 0 or not np.isfinite(epsilon):
            continue

        wavelength = 1e7 / float(nu)

        gas.set_epsilon(
            wave_length=wavelength,
            epsilon=float(epsilon),
        )

    return gas
