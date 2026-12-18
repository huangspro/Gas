"""用于绘制气体、光源、吸收池、传感器和结果的辅助函数。"""

from pathlib import Path

import matplotlib.pyplot as plt

from typing import Optional

import numpy as np
from matplotlib.figure import Figure
from matplotlib.axes import Axes

from domain.experiment_object import Gas, Light, GasAbsorptionCell
from utils.meta import Units
from domain.sensor import Sensor


def _save_figure(figure: Figure, save_path: str) -> None:
    """保存并关闭图像。

    Args:
        figure: Matplotlib 图像对象。
        save_path: 图像保存路径。
    """
    path: Path = Path(save_path)
    # 自动创建不存在的父目录
    path.parent.mkdir(parents=True, exist_ok=True)
    figure.tight_layout()
    figure.savefig(path, dpi=300)
    plt.close(figure)


def plot_gas(gas: Gas, save_path: str) -> None:
    """绘制气体的 epsilon 曲线。

    Args:
        gas: 气体对象。
        save_path: 图片保存路径。

    Example:
        plot_gas(gas, "gas.png")
    """
    figure: Figure = plt.figure()

    wavelengths: list[float] = gas.wavelengths
    epsilon_values: list[float] = [
        gas.epsilon[wavelength] for wavelength in wavelengths
    ]

    axes: Axes = figure.add_subplot(111)
    axes.plot(wavelengths, epsilon_values, label=gas.name)

    axes.set_xlabel(f"Wavelength ({Units.WAVE_LENGTH_UNIT})")
    axes.set_ylabel(f"Epsilon ({Units.MOLAR_ABSORPTIVITY_UNIT})")
    axes.set_title("Gas Absorption Spectrum")
    axes.legend()
    axes.grid()

    _save_figure(figure, save_path)


def plot_light(
    light: Light,
    save_path: str,
    label: str = "Light",
) -> None:
    """绘制光源的光强曲线。

    Args:
        light: 光源对象。
        save_path: 图片保存路径。
        label: 图例标签。

    Example:
        plot_light(light, "light.png")
    """
    figure: Figure = plt.figure()

    wavelengths: list[float] = light.wavelengths
    intensity_values: list[float] = [
        light.intensity[wavelength] for wavelength in wavelengths
    ]

    axes: Axes = figure.add_subplot(111)
    axes.plot(wavelengths, intensity_values, label=label)

    axes.set_xlabel(f"Wavelength ({Units.WAVE_LENGTH_UNIT})")
    axes.set_ylabel(f"Intensity ({Units.LIGHT_INTENSITY_UNIT})")
    axes.set_title("Light Spectrum")
    axes.legend()
    axes.grid()

    _save_figure(figure, save_path)


def plot_cell(cell: GasAbsorptionCell, save_path: str) -> None:
    """绘制吸收池的入射光和出射光。

    Args:
        cell: 吸收池对象。
        save_path: 图片保存路径。

    Example:
        cell.forward()
        plot_cell(cell, "cell.png")
    """
    figure: Figure = plt.figure()
    axes: Axes = figure.add_subplot(111)

    input_wavelengths: list[float] = cell.light_in.wavelengths
    input_intensities: list[float] = [
        cell.light_in.intensity[wavelength] for wavelength in input_wavelengths
    ]

    output_wavelengths: list[float] = cell.light_out.wavelengths
    output_intensities: list[float] = [
        cell.light_out.intensity[wavelength] for wavelength in output_wavelengths
    ]

    axes.plot(
        input_wavelengths,
        input_intensities,
        label="Input Light",
    )

    axes.plot(
        output_wavelengths,
        output_intensities,
        label="Output Light",
    )

    axes.set_xlabel(f"Wavelength ({Units.WAVE_LENGTH_UNIT})")
    axes.set_ylabel(f"Intensity ({Units.LIGHT_INTENSITY_UNIT})")
    axes.set_title("Gas Absorption")
    axes.legend()
    axes.grid()

    _save_figure(figure, save_path)


def plot_multiple(
    objects: list[Gas] | list[Light],
    save_path: str,
    labels: Optional[list[str]] = None,
    kind: str = "gas",
) -> None:
    """绘制多个 Gas 或 Light。

    Args:
        objects: Gas 或 Light 对象列表。
        save_path: 图片保存路径。
        labels: 可选的曲线标签列表。
        kind: 绘制类型，"gas" 或 "light"。

    Example:
        plot_multiple(gas_list, "gases.png")
        plot_multiple(light_list, "lights.png", kind="light")
    """
    if labels is not None and len(labels) != len(objects):
        raise ValueError("labels 数量必须与 objects 一致")

    figure: Figure = plt.figure()
    axes: Axes = figure.add_subplot(111)

    # 使用不同线型区分多条曲线
    linestyles: list[str] = ["-", "--", ":", "-."]

    for index, obj in enumerate(objects):
        label: str

        if labels is not None:
            label = labels[index]
        elif kind == "gas":
            label = obj.name if isinstance(obj, Gas) else f"Gas {index + 1}"
        else:
            label = f"Light {index + 1}"

        wavelengths: list[float] = obj.wavelengths

        values: list[float]

        if kind == "gas":
            if not isinstance(obj, Gas):
                raise TypeError("kind='gas' 时，objects 必须包含 Gas 对象")

            values = [obj.epsilon[wavelength] for wavelength in wavelengths]
        elif kind == "light":
            if not isinstance(obj, Light):
                raise TypeError("kind='light' 时，objects 必须包含 Light 对象")

            values = [obj.intensity[wavelength] for wavelength in wavelengths]
        else:
            raise ValueError("kind 必须为 'gas' 或 'light'")

        axes.plot(
            wavelengths,
            values,
            label=label,
            linestyle=linestyles[index % len(linestyles)],
        )

    axes.set_xlabel(f"Wavelength ({Units.WAVE_LENGTH_UNIT})")
    axes.set_ylabel(
        f"Epsilon ({Units.MOLAR_ABSORPTIVITY_UNIT})"
        if kind == "gas"
        else f"Intensity ({Units.LIGHT_INTENSITY_UNIT})"
    )
    axes.set_title("Gas Absorption Spectrum" if kind == "gas" else "Light Spectrum")
    axes.legend()
    axes.grid()

    _save_figure(figure, save_path)


def plot_sensor(sensor: Sensor, save_path: str) -> None:
    """绘制传感器各通道的光谱响应曲线。

    Args:
        sensor: 传感器对象。
        save_path: 图片保存路径。

    Example:
        sensor = TCS3448()
        sensor.load_sensor_setting()
        plot_sensor(sensor, "sensor.png")
    """
    figure: Figure = plt.figure()
    axes: Axes = figure.add_subplot(111)

    if not sensor.response_function:
        raise ValueError("传感器响应函数为空，请先调用 load_sensor_setting()")

    # 遍历各通道，绘制独立的响应曲线
    for channel, response_function in sensor.response_function.items():
        wavelengths: list[float] = list(response_function.keys())
        response_values: list[float] = list(response_function.values())

        axes.plot(
            wavelengths,
            response_values,
            label=channel,
        )

    axes.set_xlabel(f"Wavelength ({Units.WAVE_LENGTH_UNIT})")
    axes.set_ylabel("Relative Spectral Response")
    axes.set_title(f"{sensor.name} Spectral Response")

    axes.set_ylim(0, 1.1)
    axes.legend(title="Channels", ncol=2)
    axes.grid()

    _save_figure(figure, save_path)


def plot_gas_combination(
    results: list[dict[str, float]],
    save_path: str,
    labels: Optional[list[str]] = None,
) -> None:
    """绘制多个气体组合的浓度对比图。

    Args:
        results: 每组气体组合的浓度字典列表。
        save_path: 图片保存路径。
        labels: 可选的组合标签列表。

    Example:
        plot_gas_combination([{"CO2": 0.1}, {"CO2": 0.2}], "gas.png")
    """
    if not results:
        raise ValueError("气体组合不能为空")

    gases: list[str] = list(results[0])

    # 所有组合必须包含相同的气体种类
    if any(set(result) != set(gases) for result in results):
        raise ValueError("所有气体组合必须包含相同的气体")

    if labels is None:
        labels = [f"Combination {i + 1}" for i in range(len(results))]

    if len(labels) != len(results):
        raise ValueError("labels 数量必须与 results 一致")

    values: np.ndarray = np.array(
        [[result[gas] for gas in gases] for result in results], dtype=float
    )

    if not np.all(np.isfinite(values)):
        raise ValueError("浓度数据包含无效值")

    figure: Figure
    axes: Axes
    figure, axes = plt.subplots(figsize=(12, 6))

    # 将多组柱状图并排排列
    x: np.ndarray = np.arange(len(gases))
    width: float = 0.8 / len(results)

    for i, (label, concentrations) in enumerate(zip(labels, values)):
        axes.bar(
            x + i * width,
            concentrations,
            width,
            label=label,
        )

    # 将横轴刻度居中到每组柱状图的中间位置
    axes.set_xticks(x + width * (len(results) - 1) / 2)
    axes.set_xticklabels(gases)

    axes.set_xlabel("Gas")
    axes.set_ylabel(f"Concentration ({Units.GAS_CONCENTRATION_UNIT})")
    axes.set_title("Gas Concentration Comparison")

    axes.legend(title="Combinations")
    axes.grid(axis="y", alpha=0.3)

    _save_figure(figure, save_path)
