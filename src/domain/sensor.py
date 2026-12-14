import abc

from domain.experiment_object import Light
import math


class Sensor(abc.ABC):
    """传感器抽象基类

    定义传感器的基本属性和接口，所有具体传感器类都应继承该类，
    并实现 output() 和 load_sensor_setting() 方法。

    Attributes:
        _name (str): 传感器名称。
        sensor_input (Light): 传感器接收到的实际光信号。
        sensor_output (dict[str, float]): 传感器各通道的输出结果。
    """

    def __init__(self, name: str) -> None:
        """初始化传感器

        Args:
            name (str): 传感器名称。
        """
        self._name: str = name

        # 传感器接收到的实际光信号
        self.sensor_input: Light = Light(10, 100, 1)

        # 存储传感器各通道的输出结果
        self.sensor_output: dict[str, float] = {}

    def input(self, real_light_in: Light) -> None:
        """设置传感器接收到的实际光信号

        Args:
            real_light_in (Light): 输入到传感器的实际光信号。
        """
        self.sensor_input = real_light_in

    @abc.abstractmethod
    def output(self) -> dict[str, float]:
        """计算并返回传感器的输出结果

        该方法为抽象方法，需要由具体传感器子类实现。

        Returns:
            dict[str, float]: 传感器各通道的输出数据。
        """
        pass

    @abc.abstractmethod
    def load_sensor_setting(self) -> None:
        """加载传感器配置参数

        该方法为抽象方法，需要由具体传感器子类实现，
        用于初始化传感器的通道范围及响应参数。
        """
        pass


class TCS3448(Sensor):
    """TCS3448 光传感器模型"""

    def __init__(self) -> None:
        """初始化 TCS3448 传感器"""
        super().__init__("TCS3448")

        # 各通道波长响应范围
        self.channel_ranges: dict[str, tuple[float, float]] = {}

        # 各通道独立的高斯响应参数
        self.response_function: dict[str, dict[float, float]] = {}

        # 各通道独立积分时间，单位：秒
        self.channel_integral_times: dict[str, float] = {}

        # 传感器增益
        self.gain: int = 50

    def generate_response_function(self) -> None:
        """根据各通道波长范围生成独立的高斯响应函数"""

        self.response_function = {}

        for channel, (min_wl, max_wl) in self.channel_ranges.items():
            # 高斯分布中心波长
            mu = (min_wl + max_wl) / 2

            # 高斯分布标准差，响应范围覆盖约 ±3σ
            sigma = (max_wl - min_wl) / 6

            # 每个通道独立生成响应函数
            self.response_function[channel] = {
                wavelength: math.exp(-((wavelength - mu) ** 2) / (2 * sigma**2))
                for wavelength in range(math.ceil(min_wl), math.floor(max_wl) + 1)
            }

    def output(self) -> dict[str, float]:
        """计算各通道输出值"""

        self.sensor_output = {}

        for channel, response_function in self.response_function.items():
            integral_time = self.channel_integral_times.get(channel, 0.01)

            output_value = 0.0

            # 遍历当前通道独立的光谱响应函数
            for wavelength, response in response_function.items():
                intensity = self.sensor_input.get_intensity(wavelength)

                output_value += response * intensity

            # 考虑积分时间和传感器增益
            self.sensor_output[channel] = output_value * integral_time * self.gain

        return self.sensor_output

    def load_sensor_setting(self) -> None:
        """加载 TCS3448 传感器配置参数"""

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

        # 初始化各通道独立积分时间，单位：秒
        self.channel_integral_times = {channel: 0.01 for channel in self.channel_ranges}

        # 生成各通道独立的高斯响应函数
        self.generate_response_function()


if __name__ == "__main__":
    from utils.visualize import plot_sensor

    # 创建 TCS3448 传感器
    sensor = TCS3448()

    # 加载传感器配置，生成各通道响应函数
    sensor.load_sensor_setting()

    # 绘制传感器光谱响应曲线
    plot_sensor(sensor, "../../data/visualize/tcs3448_response.png")

    print("TCS3448 传感器响应曲线绘制完成！")