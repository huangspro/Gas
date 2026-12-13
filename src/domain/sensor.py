import abc

from domain.experiment_object import Light


class Sensor(abc.ABC):
    """传感器抽象基类。

    定义传感器的基本属性和接口，所有具体传感器类都应继承该类，
    并实现 output() 方法。

    Attributes:
        _name (str): 传感器名称。
        sensor_input (Light): 传感器接收到的实际光信号。
        sensor_output (dict[str, float]): 传感器各通道的输出结果。
    """

    def __init__(self, name: str) -> None:
        """初始化传感器。

        Args:
            name (str): 传感器名称。
        """
        self._name: str = name

        # 传感器接收到的实际光信号，默认初始化为零光强。
        self.sensor_input: Light = Light(10, 100, 1)

        # 存储传感器各通道的输出结果。
        self.sensor_output: dict[str, float] = {}

    def real_input(self, real_light_in: Light) -> None:
        """设置传感器接收到的实际光信号。

        Args:
            real_light_in (Light): 输入到传感器的实际光信号。
        """
        self.sensor_input = real_light_in

    @abc.abstractmethod
    def output(self) -> dict[str, float]:
        """计算并返回传感器的输出结果。

        该方法为抽象方法，需要由具体传感器子类实现。

        Returns:
            dict[str, float]: 传感器各通道的输出数据。
        """
        pass


class TCS3448(Sensor):
    """TCS3448 光传感器模型。"""

    def __init__(self) -> None:
        """初始化 TCS3448 传感器。"""
        super().__init__("TCS3448")

        # 存储不同波长对应的传感器响应系数。
        self.response_function: dict[float, float] = {}

        # 各通道的波长响应范围，Key 为通道名称。
        self.channel_ranges: dict[str, tuple[float, float]] = {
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

    def output(self) -> dict[str, float]:
        """计算 TCS3448 各通道的输出值。

        Returns:
            dict[str, float]: 以通道名称为 Key 的输出结果。
        """

        # 初始化各通道输出值。
        self.sensor_output = {channel: 0.0 for channel in self.channel_ranges}

        # 遍历所有通道。
        for channel, (min_wl, max_wl) in self.channel_ranges.items():
            # 遍历光谱响应函数中的所有波长。
            for wave_length, response in self.response_function.items():
                # 判断波长是否处于当前通道的响应范围内。
                if min_wl <= wave_length <= max_wl:
                    self.sensor_output[channel] += (
                        response * self.sensor_input.get_intensity(wave_length)
                    )

        return self.sensor_output
