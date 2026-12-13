import abc
import subprocess


class Algorithm(abc.ABC):
    """算法抽象基类，定义算法的统一接口。

    所有具体算法均应继承该类，并实现 run() 方法。
    该类负责管理算法的名称、输入数据、输出数据，
    并提供算法执行结果的评分接口。

    Attributes:
        name (str): 算法名称。
        al_input (list[float]): 算法输入数据。
        al_output (list[float]): 算法输出数据。
    """

    def __init__(self, name: str) -> None:
        """初始化算法对象。

        设置算法名称，并初始化输入数据和输出数据。

        Args:
            name (str): 算法名称。
        """
        self.name: str = name
        self.al_input: list[float] = []
        self.al_output: list[float] = []

    def algorithm_input(self, al_input: list[float]) -> None:
        """设置算法的输入数据。

        Args:
            al_input (list[float]): 算法需要处理的输入数据。

        Example:
            >>> algorithm.algorithm_input([1.0, 2.0, 3.0])
        """
        self.al_input = al_input

    @abc.abstractmethod
    def run(self) -> list[float]:
        """执行算法并返回计算结果。

        该方法为抽象方法，具体算法子类必须实现此方法。
        算法应根据 al_input 完成计算，并返回处理结果。

        Returns:
            list[float]: 算法执行后的输出数据。

        Example:
            >>> result = algorithm.run()
            >>> print(result)
        """
        pass


class CAlgorithm(Algorithm):
    """基于外部可执行文件的算法实现类。

    该类通过 Python subprocess 模块调用外部可执行文件，
    并通过标准输入流（stdin）向程序传递算法输入数据，
    通过标准输出流（stdout）获取算法计算结果。

    外部程序应遵循约定的输入输出格式：
        1. 从标准输入流读取算法输入数据。
        2. 完成算法计算。
        3. 将计算结果写入标准输出流。
        4. 输出结果应由空格分隔，以便解析为浮点数。

    Attributes:
        exe_path (str): 外部可执行文件的路径。
    """

    def __init__(self, name: str, exe_path: str) -> None:
        """初始化外部可执行文件算法对象。

        设置算法名称和外部可执行文件路径。

        Args:
            name (str): 算法名称。
            exe_path (str): 外部可执行文件的路径。
                可以是绝对路径，也可以是相对于当前工作目录的路径。
        """
        super().__init__(name)
        self.exe_path: str = exe_path

    def run(self) -> list[float]:
        """执行外部可执行文件算法并返回计算结果。

        将算法输入数据转换为字符串，通过标准输入流传递给
        外部可执行文件，并捕获程序的标准输出流和标准错误流。

        外部程序执行完成后，解析标准输出中的数据，
        将其转换为浮点数列表并作为算法输出结果。

        Returns:
            list[float]: 外部算法执行后的浮点数结果列表。

        Raises:
            RuntimeError: 外部可执行文件执行失败，
                即进程返回非零退出码。
            ValueError: 标准输出中包含无法转换为浮点数的数据。
            OSError: 无法启动外部可执行文件，例如文件不存在
                或缺少执行权限。

        Example:
            >>> algorithm = CAlgorithm("example", "./algorithm")
            >>> algorithm.algorithm_input([1.0, 2.0, 3.0])
            >>> result = algorithm.run()
            >>> print(result)
        """
        result: subprocess.CompletedProcess[str] = subprocess.run(
            [self.exe_path],
            input=" ".join(map(str, self.al_input)) + "\n",
            capture_output=True,
            text=True,
        )

        if result.returncode != 0:
            raise RuntimeError(
                f"算法执行失败，退出码：{result.returncode}，错误信息：{result.stderr}"
            )

        self.al_output = [float(i) for i in result.stdout.split()]

        return self.al_output
