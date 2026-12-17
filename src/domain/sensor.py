"""传感器抽象以及 TCS3448 光谱传感器模型。"""

import abc
import math

from domain.experiment_object import Light


class Sensor(abc.ABC):
    """光谱传感器的抽象基类。

    子类必须实现 output() 和 load_sensor_setting()。

    Attributes:
        name: 传感器显示名称。
        sensor_input: 传感器接收到的光信号。
        sensor_output: 所有传感器通道的输出值。
    """

    def __init__(self, name: str) -> None:
        """初始化传感器。

        Args:
            name: 传感器显示名称。
        """
        self.name: str = name

        # 默认输入信号，可通过 input() 替换。
        self.sensor_input: Light = Light(10, 100, 1)
        # 各通道独立的高斯响应参数。
        self.response_function: dict[str, dict[float, float]] = {}
        # 保存所有通道最新的输出值。
        self.sensor_output: dict[str, float] = {}

    def input(self, real_light_in: Light) -> None:
        """设置传感器实际接收到的光信号。

        Args:
            real_light_in: 输入光信号。
        """
        self.sensor_input = real_light_in

    @abc.abstractmethod
    def output(self) -> dict[str, float]:
        """计算并返回传感器各通道输出。

        Returns:
            通道名称到输出值的映射。
        """
        pass

    @abc.abstractmethod
    def load_sensor_setting(self) -> None:
        """加载传感器配置参数。"""
        pass


class TCS3448(Sensor):
    """TCS3448 多通道光谱传感器模型。

    Attributes:
        channel_ranges: 各通道的波长范围，单位为 nm。
        response_function: 各通道的高斯光谱响应。
        channel_integral_times: 各通道积分时间，单位为秒。
        gain: 传感器增益值。
    """

    def __init__(self) -> None:
        """初始化 TCS3448 传感器并加载通道设置。"""
        super().__init__("TCS3448")

        # 各通道的波长响应范围。
        self.channel_ranges: dict[str, tuple[float, float]] = {}

        # 各通道独立的高斯响应参数。
        self.response_function: dict[str, dict[float, float]] = {}

        # 各通道独立的积分时间，单位为秒。
        self.channel_integral_times: dict[str, float] = {}

        # 传感器增益。
        self.gain: int = 50
        self.load_sensor_setting()

    def generate_response_function(self) -> None:
        """为所有通道生成高斯响应函数。

        每个响应都覆盖完整的 380-1000 nm 光谱范围。
        """
        self.response_function = {}

        # 传感器模型使用的完整波长范围。
        wavelength_range = range(380, 1001)

        for channel, (min_wl, max_wl) in self.channel_ranges.items():
            # 高斯响应的中心波长。
            mu = (min_wl + max_wl) / 2

            # 选择标准差使 6 sigma 覆盖通道宽度。
            sigma = (max_wl - min_wl) / 6

            # 为该范围内的每个波长生成高斯响应。
            self.response_function[channel] = {
                wavelength: math.exp(-((wavelength - mu) ** 2) / (2 * sigma**2))
                for wavelength in wavelength_range
            }

    def output(self) -> dict[str, float]:
        """计算所有通道的输出值。

        Returns:
            通道名称到传感器积分输出的映射。

        Example:
            sensor.input(light)
            result = sensor.output()
        """
        self.sensor_output = {}

        for channel, response_function in self.response_function.items():
            integral_time = self.channel_integral_times.get(channel, 0.01)

            output_value = 0.0

            # 对所有采样波长求响应加权光强之和。
            for wavelength, response in response_function.items():
                intensity = self.sensor_input.get_intensity(wavelength)

                output_value += response * intensity

            # 乘上积分时间和传感器增益。
            self.sensor_output[channel] = output_value * integral_time * self.gain

        return self.sensor_output

    def load_sensor_setting(self) -> None:
        """加载通道范围并初始化通道设置。"""
        self.channel_ranges = {
            "F1": (397, 417),
            "F2": (414, 434),
            "FZ": (440, 460),
            "F3": (463, 483),
            "F4": (506, 526),
            "FY": (550, 570),
            "F5": (536, 556),
            "FXL": (586, 606),
            "F6": (626, 646),
            "F7": (677, 697),
            "F8": (738, 758),
            "NIR": (845, 865),
        }

        # 初始化各通道独立的积分时间，单位为秒。
        self.channel_integral_times = {channel: 0.01 for channel in self.channel_ranges}

        # 为所有通道生成光谱响应函数。
        self.generate_response_function()
