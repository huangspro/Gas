import hapi


class Units:
    def __init__(self):
        pass

    LIGHT_INTENSITY_UNIT: str = "W/m²"
    GAS_CONCENTRATION_UNIT: str = "ppm"
    LIGHT_PATH_DISTANCE_UNIT: str = "m"
    WAVE_NUMBER_UNIT: str = "cm⁻¹"
    ABSORPTION_UNIT: str = "1"
    AREA_UNIT: str = "m²"
    WAVE_LENGTH_UNIT: str = "nm"


# HITRAN 分子编号字典
Hitran_GAS_ID: dict[str, int] = {
    "H2O": 1,
    "CO2": 2,
    "O3": 3,
    "N2O": 4,
    "CO": 5,
    "CH4": 6,
    "O2": 7,
    "NO": 8,
    "SO2": 9,
    "NO2": 10,
    "NH3": 11,
    "HNO3": 12,
    "OH": 13,
    "HF": 14,
    "HCl": 15,
    "HBr": 16,
    "HI": 17,
    "ClO": 18,
    "OCS": 19,
    "H2CO": 20,
    "HOCl": 21,
    "N2": 22,
    "HCN": 23,
    "CH3Cl": 24,
    "H2O2": 25,
    "C2H2": 26,
    "C2H6": 27,
    "PH3": 28,
    "COF2": 29,
    "SF6": 30,
    "H2S": 31,
    "HCOOH": 32,
}


def get_hitran_gas_id(gas: str) -> int:
    """
    根据气体分子名称获取 HITRAN GAS_ID。

    Parameters
    ----------
    gas : str
        分子名称，例如 H2O、CO2、CH4。

    Returns
    -------
    int
        HITRAN 分子编号。
    """
    gas: str = gas.strip().upper()

    for name, gas_id in Hitran_GAS_ID.items():
        if name.upper() == gas:
            return gas_id

    raise ValueError(
        f"不支持的气体分子: {gas}，支持的分子有: {list(Hitran_GAS_ID.keys())}"
    )


def download_hitran(
    gas: str,
    iso_id: int,
    nu_min: float,
    nu_max: float,
    save_path: str = "./data",
) -> str:

    gas_id = get_hitran_gas_id(gas)
    hapi.db_begin(save_path)
    table_name = f"{gas.upper()}_iso{iso_id}_{nu_min}_{nu_max}"
    # 检查本地数据表是否已经存在
    if table_name in hapi.tableList():
        return table_name

    # 不存在则下载
    hapi.fetch(
        table_name,
        gas_id,
        iso_id,
        nu_min,
        nu_max,
    )

    return table_name
