import abc

from domain.experiment_object import Light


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

    def real_input(self, real_light_in: Light) -> None:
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
    """TCS3448 光传感器模型

    用于模拟 TCS3448 光传感器对不同波长光信号的响应，
    根据各通道的波长响应范围和响应系数计算通道输出。

    Attributes:
        channel_ranges (dict[str, tuple[float, float]]):
            各通道对应的波长响应范围，Key 为通道名称，
            Value 为波长范围的最小值和最大值。
        response_function (dict[float, float]):
            波长与传感器响应系数的映射关系。
        integral_time (float): 传感器积分时间。
        gain (int): 传感器增益。
    """

    def __init__(self) -> None:
        """初始化 TCS3448 传感器"""
        super().__init__("TCS3448")

        # 存储不同波长对应的传感器响应系数
        self.channel_ranges: dict[str, tuple[float, float]] = {}
        self.response_function: dict[float, float] = {}
        self.integral_time: float = 0.01
        self.gain: int = 50

    def output(self) -> dict[str, float]:
        """计算 TCS3448 各通道的输出值

        根据各通道的波长响应范围，遍历传感器响应函数，
        对范围内各波长的入射光强进行加权累加，
        得到对应通道的输出结果。

        Returns:
            dict[str, float]: 以通道名称为 Key 的输出结果。
        """

        # 初始化各通道输出值
        self.sensor_output = {channel: 0.0 for channel in self.channel_ranges}

        # 遍历所有通道
        for channel, (min_wl, max_wl) in self.channel_ranges.items():
            # 遍历光谱响应函数中的所有波长
            for wave_length, response in self.response_function.items():
                # 判断波长是否处于当前通道的响应范围内
                if min_wl <= wave_length <= max_wl:
                    self.sensor_output[channel] += (
                        response * self.sensor_input.get_intensity(wave_length)
                    )

        return self.sensor_output

    def load_sensor_setting(self) -> None:
        """加载 TCS3448 传感器配置参数

        初始化各通道的波长响应范围，定义传感器能够检测的
        不同波段及其对应的通道名称。
        """

        # 各通道的波长响应范围，Key 为通道名称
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
