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


import matplotlib.pyplot as plt
from typing import Optional, Union


class Visualization:
    """
    光谱可视化类。

    支持绘制单个或多个 Light 对象的光谱曲线。
    """

    @staticmethod
    def plot_light(
        lights: Union["Light", list["Light"]],
        labels: Optional[list[str]] = None,
        title: str = "Light Spectrum",
        save_path: Optional[str] = None,
        show: bool = True,
    ):
        """
        绘制一个或多个 Light 对象的光强曲线。

        Args:
            lights:
                单个 Light 对象，或者 Light 对象列表。

            labels:
                每条曲线对应的名称。
                如果不指定，则自动生成名称。

            title:
                图像标题。

            save_path:
                图片保存路径，例如 spectrum.png。
                None 表示不保存。

            show:
                是否显示图像。

        Returns:
            matplotlib.figure.Figure:
                返回绘制完成的 Figure 对象。
        """

        # 统一转换为列表
        if isinstance(lights, Light):
            lights = [lights]

        if not lights:
            raise ValueError("至少需要一个 Light 对象")

        if labels is None:
            labels = [f"Light {i + 1}" for i in range(len(lights))]

        if len(labels) != len(lights):
            raise ValueError("labels 数量必须与 lights 数量一致")

        fig, ax = plt.subplots(figsize=(12, 6))

        for light, label in zip(lights, labels):
            if not light.wavelengths:
                continue

            wavelengths = light.wavelengths

            intensities = [light.intensity[wavelength] for wavelength in wavelengths]

            ax.plot(
                wavelengths,
                intensities,
                linewidth=1.8,
                label=label,
            )

        # 坐标轴及标题
        ax.set_title(title, fontsize=15)

        ax.set_xlabel(
            "Wavelength (nm)",
            fontsize=12,
        )

        ax.set_ylabel(
            r"Spectral Irradiance "
            r"(W m$^{-2}$ nm$^{-1}$)",
            fontsize=12,
        )

        # 网格
        ax.grid(
            True,
            linestyle="--",
            alpha=0.4,
        )

        # 图例
        ax.legend()

        # 自动调整布局
        fig.tight_layout()

        # 保存图片
        if save_path is not None:
            fig.savefig(
                save_path,
                dpi=300,
                bbox_inches="tight",
            )

        if show:
            plt.show()

        return fig

    @staticmethod
    def plot_gas_absorbance(
        gases: Union["Gas", list["Gas"]],
        labels: Optional[list[str]] = None,
        title: str = "Gas Absorption Spectrum",
        mode: str = "epsilon",
        light_path_distance: float = 1.0,
        save_path: Optional[str] = None,
        show: bool = True,
    ):
        """
        绘制一个或多个气体的光谱吸收曲线。

        Args:
            gases:
                单个 Gas 对象或 Gas 对象列表。

            labels:
                每条曲线的名称。

            title:
                图像标题。

            mode:
                epsilon: 绘制摩尔吸光系数。
                absorbance: 绘制实际吸光度。

            light_path_distance:
                光程长度，单位 cm。
                仅在 absorbance 模式下使用。

            save_path:
                图片保存路径。

            show:
                是否显示图片。

        Returns:
            matplotlib.figure.Figure
        """

        # 统一转换为列表
        if isinstance(gases, Gas):
            gases = [gases]

        if not gases:
            raise ValueError("至少需要一个 Gas 对象")

        if mode not in ("epsilon", "absorbance"):
            raise ValueError("mode 必须为 'epsilon' 或 'absorbance'")

        if mode == "absorbance" and light_path_distance <= 0:
            raise ValueError("光程长度必须大于 0")

        # 默认曲线名称
        if labels is None:
            labels = [gas.name for gas in gases]

        if len(labels) != len(gases):
            raise ValueError("labels 数量必须与 gases 数量一致")

        fig, ax = plt.subplots(figsize=(12, 6))

        for gas, label in zip(gases, labels):
            if not gas.wavelengths:
                continue

            wavelengths = gas.wavelengths

            if mode == "epsilon":
                values = [gas.epsilon[wavelength] for wavelength in wavelengths]

            else:
                # Beer-Lambert 定律
                # A = epsilon * concentration * path_length

                values = [
                    gas.epsilon[wavelength] * gas.concentration * light_path_distance
                    for wavelength in wavelengths
                ]

            ax.plot(
                wavelengths,
                values,
                linewidth=1.8,
                label=label,
            )

        # 标题
        ax.set_title(title, fontsize=15)

        # 横坐标
        ax.set_xlabel(
            "Wavelength (nm)",
            fontsize=12,
        )

        # 纵坐标
        if mode == "epsilon":
            ax.set_ylabel(
                r"Molar Absorptivity "
                r"(L mol$^{-1}$ cm$^{-1}$)",
                fontsize=12,
            )
        else:
            ax.set_ylabel(
                "Absorbance (a.u.)",
                fontsize=12,
            )

        # 网格
        ax.grid(
            True,
            linestyle="--",
            alpha=0.4,
        )

        # 图例
        ax.legend()

        fig.tight_layout()

        # 保存
        if save_path is not None:
            fig.savefig(
                save_path,
                dpi=300,
                bbox_inches="tight",
            )

        if show:
            plt.show()

        return fig
