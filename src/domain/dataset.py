"""用于加载和保存气体吸收光谱的数据集抽象。"""

import pickle
from abc import ABC, abstractmethod
from pathlib import Path

import hapi

from domain.experiment_object import Gas
from utils.math import calculate_absorption_spectrum, create_gas_from_spectrum
from utils.meta import Hitran_GAS_ID, download_hitran


class GasDataset(ABC):
    """气体数据集的抽象基类。

    Attributes:
        name: 数据集显示名称。
        data: 大写气体名称到 Gas 对象的映射。
    """

    def __init__(self, name: str) -> None:
        """初始化数据集。

        Args:
            name: 数据集显示名称。
        """
        self.name: str = name
        self.data: dict[str, Gas] = {}

    @abstractmethod
    def load(self) -> None:
        """将原始气体数据加载到数据集接口中。"""
        raise NotImplementedError

    @abstractmethod
    def save(self, save_dir: str | Path) -> None:
        """将每个 Gas 对象保存到本地目录。

        Args:
            save_dir: 目标保存目录。
        """
        raise NotImplementedError

    @abstractmethod
    def load_from_dir(self, load_dir: str | Path) -> None:
        """从本地目录加载数据集文件。

        Args:
            load_dir: 源加载目录。
        """
        raise NotImplementedError

    def get_gas(self, gas_name: str) -> Gas:
        """按名称获取气体。

        Args:
            gas_name: 气体名称，匹配时不区分大小写。

        Returns:
            匹配的 Gas 对象。

        Raises:
            KeyError: 数据集中不存在该气体时抛出。

        Example:
            gas = dataset.get_gas("co2")
        """
        # 将查询键统一转换为大写。
        key: str = gas_name.strip().upper()

        if key not in self.data:
            raise KeyError(f"Gas '{key}' not found in {self.name}")

        return self.data[key]

    def __len__(self) -> int:
        """返回数据集中气体条目的数量。"""
        return len(self.data)


class HitranGasDataset(GasDataset):
    """由 HAPI 支持的 HITRAN 气体数据集。

    Attributes:
        data_dir: 用于存放 HAPI 数据库文件和缓存数据的目录。
        gas_names: 大写气体名称列表。
        nu_min: 最小波数，单位为 cm^-1。
        nu_max: 最大波数，单位为 cm^-1。
        iso_id: HITRAN 同位素编号。
        temperature: 温度，单位为 K。
        pressure: 压强，单位为 atm。
        step: 波数采样步长，单位为 cm^-1。
        tables: 气体名称到 HAPI 数据表名称的映射。
    """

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
        """初始化 HITRAN 数据集配置。

        Args:
            data_dir: 存放 HAPI 数据库文件的目录。
            gas_names: 待加载的气体名称列表。
            nu_min: 最小波数，单位为 cm^-1。
            nu_max: 最大波数，单位为 cm^-1。
            iso_id: HITRAN 同位素编号。
            temperature: 温度，单位为 K。
            pressure: 压强，单位为 atm。
            step: 波数采样步长，单位为 cm^-1。

        Raises:
            ValueError: 范围、步长、温度、压强或气体名称无效时抛出。

        Example:
            dataset = HitranGasDataset(
                "data/hitran",
                ["CO2", "CH4"],
                10000.0,
                27000.0,
            )
        """
        super().__init__("HITRAN Gas Dataset")

        if nu_min >= nu_max:
            raise ValueError("nu_min 必须小于 nu_max")

        if step <= 0:
            raise ValueError("step 必须大于 0")

        if temperature <= 0 or pressure <= 0:
            raise ValueError("温度和压力必须大于 0")

        self.data_dir: Path = Path(data_dir)
        self.gas_names: list[str] = [gas.strip().upper() for gas in gas_names]

        self.nu_min: float = nu_min
        self.nu_max: float = nu_max
        self.iso_id: int = iso_id

        self.temperature: float = temperature
        self.pressure: float = pressure
        self.step: float = step

        self.tables: dict[str, str] = {}

        # 在执行任何 HAPI 操作前先校验所有气体名称。
        for gas_name in self.gas_names:
            if gas_name not in Hitran_GAS_ID:
                raise ValueError(f"Unsupported HITRAN gas: {gas_name}")

    def _file_path(self, directory: Path, gas_name: str) -> Path:
        """构建气体的缓存文件路径。

        Args:
            directory: 存放缓存文件的目录。
            gas_name: 气体名称。

        Returns:
            缓存文件路径。
        """
        return (
            directory / f"{gas_name}_iso{self.iso_id}_{self.nu_min}_{self.nu_max}.pkl"
        )

    def load(self) -> None:
        """下载缺失的 HITRAN 数据并计算吸收光谱。

        Raises:
            RuntimeError: HITRAN 数据下载失败时抛出。
            ValueError: 未生成有效吸收光谱时抛出。

        Example:
            dataset.load()
        """
        self.data_dir.mkdir(parents=True, exist_ok=True)
        hapi.db_begin(str(self.data_dir))

        for gas_name in self.gas_names:
            # 跳过已经加载的气体。
            if gas_name in self.data:
                continue

            table_name: str | None = download_hitran(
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

            # 拒绝空光谱，而不是静默跳过该气体。
            if len(nu) == 0:
                raise ValueError(f"未获得有效吸收光谱: {gas_name}")

            self.data[gas_name] = create_gas_from_spectrum(
                gas_name=gas_name,
                wavenumbers=nu,
                absorption=absorption,
            )

    def save(self, save_dir: str | Path) -> None:
        """将数据集中的每个 Gas 保存为单独的 pickle 文件。

        Args:
            save_dir: 目标保存目录。
        """
        save_dir: Path = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        for gas_name, gas in self.data.items():
            file_path: Path = self._file_path(save_dir, gas_name)

            with file_path.open("wb") as f:
                pickle.dump(
                    gas,
                    f,
                    protocol=pickle.HIGHEST_PROTOCOL,
                )

    def load_from_dir(self, load_dir: str | Path) -> None:
        """从本地目录加载缓存的 pickle 文件。

        缺失或损坏的气体会通过 load() 重新下载并计算，然后保存回该目录。

        Args:
            load_dir: 数据集缓存目录。

        Raises:
            NotADirectoryError: load_dir 存在但不是目录时抛出。
        """
        load_dir: Path = Path(load_dir)

        if load_dir.exists() and not load_dir.is_dir():
            raise NotADirectoryError(f"Expected a directory: {load_dir}")

        load_dir.mkdir(parents=True, exist_ok=True)

        self.data.clear()

        missing_gases: list[str] = []

        # 检查每个气体的缓存 pickle 文件。
        for gas_name in self.gas_names:
            file_path: Path = self._file_path(load_dir, gas_name)

            if not file_path.exists():
                missing_gases.append(gas_name)
                continue

            try:
                with file_path.open("rb") as f:
                    self.data[gas_name] = pickle.load(f)
            except (EOFError, pickle.UnpicklingError, OSError):
                # 将空文件或损坏的缓存文件视为缺失。
                missing_gases.append(gas_name)

        # 下载并保存所有缺失的气体。
        if missing_gases:
            original_gas_names: list[str] = self.gas_names
            original_data_dir: Path = self.data_dir

            try:
                # 只处理缺失的气体。
                self.gas_names = missing_gases

                # 将 HAPI 数据库指向当前加载目录。
                self.data_dir = load_dir

                # 下载并计算吸收光谱。
                self.load()

                # 保存新生成的气体对象。
                for gas_name in missing_gases:
                    if gas_name not in self.data:
                        continue

                    file_path: Path = self._file_path(load_dir, gas_name)

                    with file_path.open("wb") as f:
                        pickle.dump(
                            self.data[gas_name],
                            f,
                            protocol=pickle.HIGHEST_PROTOCOL,
                        )

            finally:
                # 恢复原始配置和 HAPI 数据库路径。
                self.gas_names = original_gas_names
                self.data_dir = original_data_dir
                hapi.db_begin(str(self.data_dir))
