import abc

from gas.experiment_object import Light


class Sensor(abc.ABC):
    """传感器抽象基类。

    定义传感器的基本属性和接口，所有具体传感器类都应继承该类，
    并实现 output() 方法。

    Attributes:
        _name (str): 传感器名称。
        real_input (Light): 传感器接收到的实际光信号。
        sensor_output (list[float]): 传感器各通道的输出结果。
    """

    def __init__(self, name: str):
        """初始化传感器。

        Args:
            name (str): 传感器名称。
        """
        self._name = name

        # 传感器接收到的实际光信号，默认初始化为零光强。
        self.real_input: Light = Light(0, 0, 0)

        # 存储传感器各通道的输出结果。
        self.sensor_output: list[float] = []

    def real_input(self, real_light_in):
        """设置传感器接收到的实际光信号。

        Args:
            real_light_in (Light): 输入到传感器的实际光信号。
        """
        self.real_input = real_light_in

    @abc.abstractmethod
    def output(self) -> list[float]:
        """计算并返回传感器的输出结果。

        该方法为抽象方法，需要由具体传感器子类实现。

        Returns:
            list[float]: 传感器各通道的输出数据。
        """
        pass


class TCS3448(Sensor):
    """TCS3448 光传感器模型。

    用于模拟 TCS3448 传感器对不同波长光信号的响应。

    根据各通道的波长响应范围，以及传感器在不同波长下的响应函数，
    计算各通道接收到的光信号强度。

    Attributes:
        response_function (dict[float, float]):
            传感器的光谱响应函数。
            Key 为波长，Value 为该波长对应的响应系数。

        channel_ranges (list[tuple[float, float]]):
            各个通道的波长响应范围。
            每个元素由最小波长和最大波长组成。
            列表索引对应芯片中通道的实际索引。
    """

    def __init__(self):
        """初始化 TCS3448 传感器。

        设置传感器名称，并初始化光谱响应函数和通道波长范围。
        """
        super().__init__("TCS3448")

        # 存储不同波长对应的传感器响应系数。
        self.response_function: dict[float, float] = {}

        # 存储各通道的波长响应范围。
        # 列表中的索引即为芯片中对应通道的实际索引。
        self.channel_ranges: list[tuple[float, float]] = []

    def output(self) -> list[float]:
        """计算 TCS3448 各通道的输出值。

        根据每个通道的波长响应范围，遍历光谱响应函数，
        累加该通道范围内各波长对应的输入光强与响应系数的乘积。

        计算公式：

            Output[i] = Σ (R(λ) * I(λ))

        其中：
            Output[i]: 第 i 个通道的输出值。
            R(λ): 传感器在波长 λ 下的响应系数。
            I(λ): 输入光信号在波长 λ 下的光强。

        Returns:
            list[float]: 各通道计算得到的输出值。
                列表索引与传感器通道索引对应。

        Examples:
            >>> sensor = TCS3448()
            >>> sensor.response_function = {
            ...     400.0: 0.5,
            ...     500.0: 0.8,
            ...     600.0: 0.3
            ... }
            >>> sensor.channel_ranges = [
            ...     (400.0, 500.0),
            ...     (500.0, 600.0)
            ... ]
            >>> # 设置实际光信号后计算各通道输出。
            >>> result = sensor.output()
        """
        # 初始化各通道输出值，默认输出为零。
        self.sensor_output = [0 for i in range(len(self.channel_ranges))]

        # 遍历传感器的所有通道。
        for cr in range(len(self.channel_ranges)):
            # 获取当前通道的波长响应范围。
            min_wl = self.channel_ranges[cr][0]
            max_wl = self.channel_ranges[cr][1]

            # 遍历光谱响应函数中定义的所有波长。
            for wave_length in self.response_function.keys():
                # 判断当前波长是否处于当前通道的响应范围内。
                if min_wl <= wave_length <= max_wl:
                    # 累加当前波长对应的输入光强与传感器响应系数的乘积。
                    self.sensor_output[cr] += self.response_function[
                        wave_length
                    ] * self.real_input.get_intensity(wave_length)

        # 返回所有通道的输出结果。
        return self.sensor_output
