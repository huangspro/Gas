from abc import ABC, abstractmethod
from pathlib import Path
from typing import Iterator

import hapi
from matplotlib import pyplot as plt

from domain.experiment_object import Gas
from utils.meta import Hitran_GAS_ID, download_hitran
from utils.math import (
    calculate_absorption_spectrum,
    create_gas_from_spectrum,
)
from utils.visualize import plot_multiple, plot_gas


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
        temperature: float = 296.0,
        pressure: float = 1.0,
        step: float = 0.01,
    ) -> None:
        super().__init__("HITRAN Gas Dataset")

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

    def load(self) -> None:
        """下载 HITRAN 数据并计算吸收光谱。"""

        self.data.clear()
        self.tables.clear()
        hapi.db_begin(str(self.data_dir))
        self.data_dir.mkdir(parents=True, exist_ok=True)

        for gas_name in self.gas_names:
            table_name = download_hitran(
                gas=gas_name, iso_id=self.iso_id, nu_min=self.nu_min, nu_max=self.nu_max
            )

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
                continue

            self.data[gas_name] = create_gas_from_spectrum(
                gas_name=gas_name,
                wavenumbers=nu,
                absorption=absorption,
            )


def main():
    # 1. 初始化数据集
    dataset = HitranGasDataset(
        data_dir="/home/hhy/hhy-data/Python/Gas/data/hitran_gas_data",
        gas_names=["CH4", "NO2", "CO", "CO2", "H2CO", "NO", "H2S", "C2H2"],
        nu_min=500.0,
        nu_max=4000.0,
        iso_id=1,
        temperature=296.0,
        pressure=1.0,
        step=0.01,
    )

    dataset.load()

    for gas in dataset.gas_names:
        plot_multiple(
            [dataset.get_gas(gas)],
            f"/home/hhy/hhy-data/Python/Gas/data/hitran_gas_data/{gas}",
        )


if __name__ == "__main__":
    main()
