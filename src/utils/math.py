"""数学与光谱学工具函数。"""

import numpy as np

import hapi
from scipy.optimize import lsq_linear

from domain.experiment_object import Gas


def least_squares(
    X: np.ndarray,
    Y: np.ndarray,
    lower_bound: float | np.ndarray = 0.0,
    upper_bound: float | np.ndarray = np.inf,
) -> np.ndarray:
    """求解带边界约束的线性最小二乘问题。

    求解：
        min ||X @ solution - Y||_2^2
        s.t. lower_bound <= solution <= upper_bound

    Args:
        X: 形状为 (m, n) 的系数矩阵。
        Y: 形状为 (m,) 或 (m, k) 的观测矩阵。
        lower_bound: 解的下界，默认为 0。
        upper_bound: 解的上界，默认为正无穷。

    Returns:
        np.ndarray: 形状为 (n,) 或 (n, k) 的最小二乘解。

    Raises:
        ValueError: 输入维度或边界无效时抛出。

    Example:
        X = np.array([[1.0, 2.0], [3.0, 4.0]])
        Y = np.array([5.0, 11.0])
        solution = least_squares(X, Y)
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

    # 将标量边界广播为每个求解变量对应的边界。
    lower_bound = np.broadcast_to(np.asarray(lower_bound, dtype=float), (X.shape[1],))

    upper_bound = np.broadcast_to(np.asarray(upper_bound, dtype=float), (X.shape[1],))

    if np.any(lower_bound > upper_bound):
        raise ValueError("下界不能大于上界")

    if Y.ndim == 1:
        result = lsq_linear(X, Y, bounds=(lower_bound, upper_bound), tol=1e-12)
        solution = result.x

    else:
        solutions = []

        # 独立求解 Y 的每一列。
        for i in range(Y.shape[1]):
            result = lsq_linear(
                X, Y[:, i], bounds=(lower_bound, upper_bound), tol=1e-12
            )
            solutions.append(result.x)

        solution = np.column_stack(solutions)

    return solution


# 阿伏伽德罗常数，单位 mol^-1。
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
        nu_min: 最小波数，单位为 cm^-1。
        nu_max: 最大波数，单位为 cm^-1。
        temperature: 温度，单位为 K。
        pressure: 压强，单位为 atm。
        step: 波数采样步长，单位为 cm^-1。

    Returns:
        波数数组和吸收截面数组，吸收截面单位为 cm^2/molecule。

    Example:
        nu, cross_section = calculate_absorption_spectrum(
            "CO2_iso1_10000.0_27000.0",
            10000.0,
            27000.0,
        )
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
        absorption: 吸收截面，单位为 cm^2/molecule。

    Returns:
        摩尔吸光系数，单位为 L/(mol*cm)。

    Example:
        epsilon = absorption_to_epsilon(cross_section)
    """
    # 将以分子为基准的吸收截面转换为以 10 为底的摩尔吸光系数。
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
        wavenumbers: 波数数组，单位为 cm^-1。
        absorption: 吸收截面数组，单位为 cm^2/molecule。

    Returns:
        吸光系数单位为 L/(mol*cm) 的 Gas 对象。

    Example:
        gas = create_gas_from_spectrum("CO2", nu, cross_section)
    """
    epsilon_values = absorption_to_epsilon(absorption)

    gas = Gas(
        name=gas_name,
        concentration=0.0,
    )

    for nu, epsilon in zip(wavenumbers, epsilon_values):
        # 忽略非正波数和无效的吸收截面。
        if nu <= 0 or not np.isfinite(epsilon):
            continue

        # 将波数 (cm^-1) 转换为波长 (nm)。
        wavelength = 1e7 / float(nu)
        gas.set_epsilon(
            wave_length=wavelength,
            epsilon=float(epsilon),
        )

    return gas
