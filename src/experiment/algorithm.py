import abc
import subprocess


class Algorithm(abc.ABC):
    """算法抽象基类。"""

    def __init__(self, name: str) -> None:
        self.name: str = name
        # {sensor channel name: value}
        self.al_input: dict[str, float] = {}
        # {gas name: gas concentration}
        self.al_output: dict[str, float] = {}

    def input(self, al_input: dict[str, float]) -> None:
        """设置算法输入数据。"""
        self.al_input = al_input

    @abc.abstractmethod
    def output(self) -> dict[str, float]:
        """执行算法并返回结果。"""
        pass


class CAlgorithm(Algorithm):
    """通过 subprocess 调用外部可执行文件的算法。"""

    def __init__(self, name: str, exe_path: str) -> None:
        super().__init__(name)
        self.exe_path: str = exe_path

    def output(self) -> dict[str, float]:
        """执行外部程序并解析计算结果。"""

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

        try:
            values = [float(i) for i in result.stdout.split()]
        except ValueError as e:
            raise ValueError(f"算法输出包含无法解析的数据：{result.stdout}") from e

        if len(values) % 2 != 0:
            raise ValueError("算法输出格式错误，应为成对的气体名称和浓度。")

        self.al_output = {
            str(values[i]): values[i + 1] for i in range(0, len(values), 2)
        }

        return self.al_output
