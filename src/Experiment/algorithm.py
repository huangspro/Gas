
import abc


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

    def init(self, name: str):
        """初始化算法对象。

        设置算法名称，并初始化输入数据和输出数据。

        Args:
            name (str): 算法名称。
        """
        self.name: str = name
        self.al_input: list[float] = []
        self.al_output: list[float] = []

    def algorithm_input(self, al_input: list[float]):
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

    def score(self) -> float:
        """计算算法的评分。

        用于评价当前算法的执行效果。

        Returns:
            float: 算法评分。
        """
        pass
