import numpy as np
import matplotlib.pyplot as plt

from gas.experiment_object import GasAbsorptionCell, Light, Gas
from utils.utils import Visualization


def gaussian(x, center, width, amplitude):
    """生成高斯吸收峰。"""
    return amplitude * np.exp(-0.5 * ((x - center) / width) ** 2)


# ==============================
# 1. 创建入射光
# ==============================

light = Light(
    min_wave_length=400,
    max_wave_length=800,
    step=1,
    is_flat=True,
)

light.init_flat_intensity(1.0)


# ==============================
# 2. 生成气体吸收光谱数据
# ==============================

wavelengths = np.arange(400, 801, 1)


# CO2
gas1 = Gas("CO2", 0.5)

co2_epsilon = (
    gaussian(wavelengths, 430, 12, 0.0015)
    + gaussian(wavelengths, 480, 18, 0.0025)
    + gaussian(wavelengths, 550, 15, 0.0040)
    + gaussian(wavelengths, 620, 22, 0.0030)
    + gaussian(wavelengths, 700, 18, 0.0050)
    + gaussian(wavelengths, 760, 12, 0.0020)
)

for wavelength, epsilon in zip(wavelengths, co2_epsilon):
    gas1.set_epsilon(
        float(wavelength),
        float(epsilon),
    )


# CH4
gas2 = Gas("CH4", 0.2)

ch4_epsilon = (
    gaussian(wavelengths, 415, 15, 0.0020)
    + gaussian(wavelengths, 465, 12, 0.0030)
    + gaussian(wavelengths, 520, 20, 0.0020)
    + gaussian(wavelengths, 590, 15, 0.0040)
    + gaussian(wavelengths, 660, 20, 0.0035)
    + gaussian(wavelengths, 730, 15, 0.0045)
    + gaussian(wavelengths, 785, 10, 0.0030)
)

for wavelength, epsilon in zip(wavelengths, ch4_epsilon):
    gas2.set_epsilon(
        float(wavelength),
        float(epsilon),
    )


# ==============================
# 3. 创建气体吸收池
# ==============================

cell = GasAbsorptionCell(
    light_in=light,
    gas_list=[gas1, gas2],
    light_path_distance=10.0,
)


# ==============================
# 4. 计算出射光
# ==============================

cell.forward()


# ==============================
# 5. 绘制入射光和出射光
# ==============================

Visualization.plot_light(
    lights=[
        cell.light_in,
        cell.light_out,
    ],
    labels=[
        "Input Light",
        "Output Light",
    ],
    title="Gas Absorption Spectrum",
    save_path="./light_spectrum.png",
    show=True,
)


# ==============================
# 7. 绘制气体实际吸光度
# ==============================

Visualization.plot_gas_absorbance(
    gases=[gas1, gas2],
    labels=["CO2", "CH4"],
    mode="absorbance",
    light_path_distance=10.0,
    title="Gas Absorbance Spectrum",
    save_path="./gas_absorbance.png",
    show=True,
)


print("光谱计算与绘制完成！")
