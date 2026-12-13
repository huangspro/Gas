from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterator

import hapi

from domain.experiment_object import Gas
from utils.meta import Hitran_GAS_ID
from utils.meta import download_hitran
from utils.visualize import plot_multiple


class GasDataset(ABC):
    """气体数据集抽象基类。"""

    def __init__(self, name: str) -> None:
        self.name = name
        self.data: dict[str, Gas] = {}

    @abstractmethod
    def load(self) -> None:
        """加载数据集。"""
        raise NotImplementedError

    def get_gas(self, gas_name: str) -> Gas:
        """根据气体名称获取气体对象。"""
        key = gas_name.strip().upper()

        if key not in self.data:
            raise KeyError(f"Gas '{key}' not found in {self.name}")

        return self.data[key]

    def __len__(self) -> int:
        return len(self.data)

    def __contains__(self, gas_name: object) -> bool:
        return isinstance(gas_name, str) and gas_name.strip().upper() in self.data

    def __iter__(self) -> Iterator[Gas]:
        return iter(self.data.values())


class HitranGasDataset(GasDataset):
    """基于 HAPI 的 HITRAN 气体数据集。"""

    def __init__(
        self,
        data_dir: str,
        gas_names: list[str],
        nu_min: float,
        nu_max: float,
        iso_id: int = 1,
    ) -> None:
        super().__init__("HITRAN Gas Dataset")

        self.data_dir: Path = Path(data_dir)
        self.gas_names: list[str] = [gas.strip().upper() for gas in gas_names]
        self.nu_min: float = nu_min
        self.nu_max: float = nu_max
        self.iso_id: int = iso_id

        self.tables: dict[str, str] = {}

        # 检查气体名称是否合法
        for gas_name in self.gas_names:
            if gas_name not in Hitran_GAS_ID:
                raise ValueError(f"Unsupported HITRAN gas: {gas_name}")

    def load(self) -> None:
        """下载并加载指定 HITRAN 气体数据。"""

        self.data.clear()
        self.tables.clear()

        self.data_dir.mkdir(parents=True, exist_ok=True)

        for gas_name in self.gas_names:
            # 下载 HITRAN 数据
            table_name: str = download_hitran(
                gas=gas_name,
                iso_id=self.iso_id,
                nu_min=self.nu_min,
                nu_max=self.nu_max,
                save_path=str(self.data_dir),
            )

            self.tables[gas_name] = table_name

            # 读取波数和谱线强度
            wavenumbers: list[float]
            strengths: list[float]

            wavenumbers, strengths = hapi.getColumns(
                table_name,
                ["nu", "sw"],
            )

            if len(wavenumbers) == 0:
                continue

            # 创建 Gas 对象
            gas: Gas = self._create_gas(
                gas_name,
                wavenumbers,
                strengths,
            )

            self.data[gas_name] = gas

    @staticmethod
    def _create_gas(
        gas_name: str,
        wavenumbers: list[float],
        strengths: list[float],
    ) -> Gas:
        """创建气体光谱对象。"""

        gas: Gas = Gas(name=gas_name, concentration=0.0)

        for nu, strength in zip(wavenumbers, strengths):
            nu: float = float(nu)
            strength: float = float(strength)

            if nu <= 0:
                continue

            # cm⁻¹ -> nm
            wavelength: float = 1e7 / nu

            gas.set_epsilon(
                wave_length=wavelength,
                epsilon=strength,
            )

        return gas


def test_hitran_gas_dataset() -> None:
    """测试 HITRAN 气体数据集下载。"""
    dataset: HitranGasDataset = HitranGasDataset(
        data_dir="/home/hhy/hhy-data/Python/Gas/data/hitran_gas_data",
        gas_names=["H2O", "CO2", "CH4"],
        nu_min=4000.0,
        nu_max=4020.0,
        iso_id=1,
    )

    dataset.load()

    plot_multiple(
        [dataset.get_gas(i) for i in dataset.gas_names],
        "/home/hhy/hhy-data/Python/Gas/data/visualize",
    )


if __name__ == "__main__":
    test_hitran_gas_dataset()
