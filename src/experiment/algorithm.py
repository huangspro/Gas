"""算法基类接口以及基于子进程的算法包装器。"""

import abc
import subprocess


class Algorithm(abc.ABC):
    """光谱分析算法的抽象基类。

    Attributes:
        name: 算法显示名称。
        al_input: 传感器通道名称到输入值的映射。
        al_output: 气体名称到估计浓度的映射。
    """

    def __init__(self, name: str) -> None:
        """初始化算法。

        Args:
            name: 算法显示名称。
        """
        self.name: str = name
        # {传感器通道名称: 数值}
        self.al_input: dict[str, float] = {}
        # {气体名称: 气体浓度}
        self.al_output: dict[str, float] = {}

    def input(self, al_input: dict[str, float]) -> None:
        """设置算法输入数据。

        Args:
            al_input: 传感器通道名称到输入值的映射。

        Example:
            algorithm.input({"F1": 0.5, "F2": 0.6})
        """
        self.al_input = al_input

    @abc.abstractmethod
    def output(self) -> dict[str, float]:
        """运行算法并返回输出字典。

        Returns:
            气体名称到估计浓度的映射。
        """
        pass


class CAlgorithm(Algorithm):
    """通过子进程执行外部可执行程序的算法。

    Attributes:
        exe_path: 外部可执行程序路径。
    """

    def __init__(self, name: str, exe_path: str) -> None:
        """初始化外部算法。

        Args:
            name: 算法显示名称。
            exe_path: 外部可执行程序路径。
        """
        super().__init__(name)
        self.exe_path: str = exe_path

    def output(self) -> dict[str, float]:
        """执行外部程序并解析其输出。

        Returns:
            气体名称到估计浓度的映射。

        Raises:
            RuntimeError: 外部程序以非零退出码结束时抛出。
            ValueError: 输出格式无法解析时抛出。

        Example:
            algorithm = CAlgorithm("demo", "/path/to/program")
            algorithm.input({"F1": 1.0})
            result = algorithm.output()
        """
        # 将输入格式化为以空格分隔的“通道 数值”对。
        input_data = " ".join(f"{k} {v}" for k, v in self.al_input.items()) + "\n"

        result: subprocess.CompletedProcess[str] = subprocess.run(
            [self.exe_path],
            input=input_data,
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            raise RuntimeError(
                f"算法执行失败，退出码：{result.returncode}，错误信息：{result.stderr}"
            )

        tokens = result.stdout.split()

        # 输出必须包含“气体名称/浓度”对。
        if len(tokens) % 2 != 0:
            raise ValueError("算法输出格式错误，应为成对的气体名称和浓度。")

        try:
            # 解析交替出现的气体名称和浮点数标记。
            self.al_output = {
                tokens[i]: float(tokens[i + 1]) for i in range(0, len(tokens), 2)
            }
        except ValueError as e:
            raise ValueError(f"算法输出包含无法解析的数据：{result.stdout}") from e

        return self.al_output
