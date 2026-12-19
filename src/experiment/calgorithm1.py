import math
import subprocess

from domain.experiment_object import Light
from domain.sensor import Sensor
from experiment.algorithm import CAlgorithm


class CAlgorithm1(CAlgorithm):
    """通过子进程执行外部 C++ 算法。"""

    CHANNEL_NAMES = [
        "F1", "F2", "FZ", "F3",
        "F4", "FY", "F5", "FXL",
        "F6", "F7", "F8", "NIR"
    ]

    GAS_NAMES = [
        "CO2", "NO", "CO", "CH4", "H2S"
    ]

    def __init__(
            self,
            name: str,
            exe_path: str,
            sensor: Sensor,
            reference_light: Light
    ) -> None:
        """初始化 C++ 外部算法。

        Args:
            name: 算法显示名称。
            exe_path: C++ 可执行程序路径。
        """

        super().__init__(name, exe_path)

        self.exe_path: str = exe_path
        self.mean_intensity: float = sum(reference_light.intensity.values()) / len(
            reference_light.intensity.values()
        )

        # 获取无气体时的参考输出 Y0，作为后续计算吸光度的基准
        old_input: Light = sensor.sensor_input
        sensor.input(reference_light)
        self.reference_output: dict[str, float] = sensor.output().copy()
        # 恢复传感器原来的输入，避免初始化过程改变外部传感器状态
        sensor.input(old_input)


        if not math.isfinite(self.mean_intensity):
            raise ValueError("mean_intensity must be finite")

        if self.mean_intensity <= 0:
            raise ValueError("mean_intensity must be positive")

    def input(self, al_input: dict[str, float]) -> None:
        """设置传感器通道输入。

        Example:
            algorithm.input({
                "F1": 0.5,
                "F2": 0.6
            })
        """

        if not isinstance(al_input, dict):
            raise TypeError("al_input must be a dictionary")

        new_input: dict[str, float] = {}

        for channel, value in al_input.items():

            if channel not in self.CHANNEL_NAMES:
                raise ValueError(
                    f"Unknown sensor channel: {channel}"
                )

            if isinstance(value, bool):
                raise ValueError(
                    f"Invalid sensor value: {channel}"
                )

            try:
                value = float(value)
            except (TypeError, ValueError) as e:
                raise ValueError(
                    f"Invalid sensor value: {channel}"
                ) from e

            if not math.isfinite(value):
                raise ValueError(
                    f"Sensor value must be finite: {channel}"
                )

            new_input[channel] = value

        self.al_input = new_input

    def output(self) -> dict[str, float]:
        """执行 C++ 算法并解析其输出。

        Returns:
            气体名称到估计浓度的映射。

        Raises:
            RuntimeError: C++ 程序执行失败。
            ValueError: 输出格式无法解析。
        """

        # ====================================================
        # 1. 按照 C++ 数组顺序整理传感器输入
        # ====================================================

        sensor_values = [
            self.al_input.get(channel, 0.0)
            for channel in self.CHANNEL_NAMES
        ]

        # ====================================================
        # 2. 组织标准输入
        # ====================================================

        reference_values = [
            self.reference_output.get(channel, 0.0)
            for channel in self.CHANNEL_NAMES
        ]

        input_values = [
            self.mean_intensity,
            *reference_values,
            *sensor_values
        ]

        input_text = " ".join(
            format(value, ".17g")
            for value in input_values
        )

        # ====================================================
        # 3. 启动 C++ 子进程
        # ====================================================

        try:
            process = subprocess.run(
                [self.exe_path],
                input=input_text,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=30,
                check=False
            )

        except subprocess.TimeoutExpired as e:
            raise RuntimeError(
                "C++ algorithm execution timed out"
            ) from e

        except OSError as e:
            raise RuntimeError(
                f"Failed to start C++ algorithm: {e}"
            ) from e

        # ====================================================
        # 4. 检查进程执行状态
        # ====================================================

        if process.returncode != 0:
            raise RuntimeError(
                "C++ algorithm execution failed: "
                + process.stderr.strip()
            )

        # ====================================================
        # 5. 解析 C++ 输出
        # ====================================================

        try:
            values = [
                float(x)
                for x in process.stdout.strip().split()
            ]

        except ValueError as e:
            raise ValueError(
                "Cannot parse C++ algorithm output: "
                + process.stdout
            ) from e

        if len(values) != len(self.GAS_NAMES):
            raise ValueError(
                f"Expected 5 concentrations, got {len(values)}. "
                f"Output: {process.stdout!r}"
            )

        if not all(math.isfinite(x) for x in values):
            raise ValueError(
                "C++ algorithm returned non-finite values"
            )

        # ====================================================
        # 6. 组织输出字典
        # ====================================================

        self.al_output = dict(
            zip(self.GAS_NAMES, values)
        )

        return self.al_output
