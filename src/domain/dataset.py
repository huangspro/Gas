import pickle
from abc import ABC, abstractmethod
from pathlib import Path

import hapi

from domain.experiment_object import Gas
from utils.math import calculate_absorption_spectrum, create_gas_from_spectrum
from utils.meta import Hitran_GAS_ID, download_hitran


class GasDataset(ABC):
    """气体数据集抽象基类。"""

    def __init__(self, name: str) -> None:
        self.name = name
        self.data: dict[str, Gas] = {}

    @abstractmethod
    def load(self) -> None:
        """加载原始数据集。"""
        raise NotImplementedError

    @abstractmethod
    def save(self, save_dir: str | Path) -> None:
        """将数据集中的每个 Gas 单独保存到本地。"""
        raise NotImplementedError

    @abstractmethod
    def load_from_dir(self, load_dir: str | Path) -> None:
        """从本地目录加载数据集。"""
        raise NotImplementedError

    def get_gas(self, gas_name: str) -> Gas:
        key = gas_name.strip().upper()

        if key not in self.data:
            raise KeyError(f"Gas '{key}' not found in {self.name}")

        return self.data[key]

    def __len__(self) -> int:
        return len(self.data)


class HitranGasDataset(GasDataset):
    """基于 HAPI 的 HITRAN 气体数据集。"""

    def __init__(
        self,
        data_dir: str,
        gas_names: list[str],
        nu_min: float,
        nu_max: float,
        iso_id: int = 1,
        temperature: float = 296.0,
        pressure: float = 1.0,
        step: float = 0.2,
    ) -> None:
        super().__init__("HITRAN Gas Dataset")

        if nu_min >= nu_max:
            raise ValueError("nu_min 必须小于 nu_max")

        if step <= 0:
            raise ValueError("step 必须大于 0")

        if temperature <= 0 or pressure <= 0:
            raise ValueError("温度和压力必须大于 0")

        self.data_dir = Path(data_dir)
        self.gas_names = [gas.strip().upper() for gas in gas_names]

        self.nu_min = nu_min
        self.nu_max = nu_max
        self.iso_id = iso_id

        self.temperature = temperature
        self.pressure = pressure
        self.step = step

        self.tables: dict[str, str] = {}

        for gas_name in self.gas_names:
            if gas_name not in Hitran_GAS_ID:
                raise ValueError(f"Unsupported HITRAN gas: {gas_name}")

    def _file_path(self, directory: Path, gas_name: str) -> Path:
        """生成气体缓存文件路径。"""
        return (
            directory / f"{gas_name}_iso{self.iso_id}_{self.nu_min}_{self.nu_max}.pkl"
        )

    def load(self) -> None:
        """下载缺失的 HITRAN 数据并计算吸收光谱。"""

        self.data_dir.mkdir(parents=True, exist_ok=True)
        hapi.db_begin(str(self.data_dir))

        for gas_name in self.gas_names:
            # 已经加载的气体直接跳过
            if gas_name in self.data:
                continue

            table_name = download_hitran(
                gas=gas_name,
                iso_id=self.iso_id,
                nu_min=self.nu_min,
                nu_max=self.nu_max,
            )

            if table_name is None:
                raise RuntimeError(f"下载 HITRAN 数据失败: {gas_name}")

            self.tables[gas_name] = table_name

            nu, absorption = calculate_absorption_spectrum(
                table_name=table_name,
                nu_min=self.nu_min,
                nu_max=self.nu_max,
                temperature=self.temperature,
                pressure=self.pressure,
                step=self.step,
            )

            if len(nu) == 0:
                raise ValueError(f"未获得有效吸收光谱: {gas_name}")

            self.data[gas_name] = create_gas_from_spectrum(
                gas_name=gas_name,
                wavenumbers=nu,
                absorption=absorption,
            )

    def save(self, save_dir: str | Path) -> None:
        """
        将数据集中的每个 Gas 独立保存为 pickle 文件。

        Args:
            save_dir: 保存目录。
        """

        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        for gas_name, gas in self.data.items():
            file_path = self._file_path(save_dir, gas_name)

            with file_path.open("wb") as f:
                pickle.dump(
                    gas,
                    f,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )

    def load_from_dir(self, load_dir: str | Path) -> None:
        """
        从本地目录加载 pickle 文件。

        如果目录或某种气体的数据不存在，则自动调用 load()
        下载并计算缺失的数据，然后保存到本地。

        Args:
            load_dir: 数据集保存目录。
        """

        load_dir = Path(load_dir)

        if load_dir.exists() and not load_dir.is_dir():
            raise NotADirectoryError(f"Expected a directory: {load_dir}")

        load_dir.mkdir(parents=True, exist_ok=True)

        self.data.clear()

        missing_gases = []

        # 检查本地数据
        for gas_name in self.gas_names:
            file_path = self._file_path(load_dir, gas_name)

            if not file_path.exists():
                missing_gases.append(gas_name)
                continue

            try:
                with file_path.open("rb") as f:
                    self.data[gas_name] = pickle.load(f)
            except (EOFError, pickle.UnpicklingError, OSError):
                missing_gases.append(gas_name)

        # 下载并保存缺失的气体
        if missing_gases:
            original_gas_names = self.gas_names
            original_data_dir = self.data_dir

            try:
                # 仅处理缺失的气体
                self.gas_names = missing_gases

                # HAPI 数据库使用当前加载目录
                self.data_dir = load_dir

                # 下载并计算吸收光谱
                self.load()

                # 保存新下载的气体
                for gas_name in missing_gases:
                    if gas_name not in self.data:
                        continue

                    file_path = self._file_path(load_dir, gas_name)

                    with file_path.open("wb") as f:
                        pickle.dump(
                            self.data[gas_name],
                            f,
                            protocol=pickle.HIGHEST_PROTOCOL,
                        )

            finally:
                # 恢复原始配置
                self.gas_names = original_gas_names
                self.data_dir = original_data_dir
                hapi.db_begin(str(self.data_dir))
