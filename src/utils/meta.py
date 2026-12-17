"""物理单位、常量和 HITRAN 气体辅助函数。"""

import math

import hapi

# 自然对数与常用对数之间的换算关系。
LN10: float = math.log(10.0)


class Units:
    """项目中统一使用的标准单位字符串。"""

    LIGHT_INTENSITY_UNIT: str = "W/m²"
    GAS_CONCENTRATION_UNIT: str = "mol/L"
    LIGHT_PATH_DISTANCE_UNIT: str = "m"
    WAVE_NUMBER_UNIT: str = "cm⁻¹"
    ABSORPTION_UNIT: str = "1"
    MOLAR_ABSORPTIVITY_UNIT: str = "L/(mol·cm)"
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
    "HO2": 33,
    "O": 34,
    "ClONO2": 35,
    "NO+": 36,
    "HOBr": 37,
    "C2H4": 38,
    "CH3OH": 39,
    "CH3Br": 40,
    "CH3CN": 41,
    "CF4": 42,
    "C4H2": 43,
    "HC3N": 44,
    "H2": 45,
    "CS": 46,
    "SO3": 47,
    "C2N2": 48,
    "COCl2": 49,
    "SO": 50,
    "CH3F": 51,
    "GeH4": 52,
    "CS2": 53,
    "CH3I": 54,
    "NF3": 55,
    "C3H4": 56,
    "CH2NH": 57,
    "CH3": 58,
    "CSO": 59,
    "C3H8": 61,
    "C2HD": 62,
    "CH3D": 63,
    "H2CS": 64,
    "HCO": 65,
    "SO2F2": 66,
    "HOCOOH": 67,
    "C3H6": 68,
    "CH3CHO": 69,
    "CH3COOH": 70,
    "C4H": 71,
    "CH3SH": 72,
    "C2H5OH": 73,
    "C2H5CN": 74,
    "C2H3CN": 75,
    "C2H5CHO": 76,
    "C2H5COOH": 77,
    "C3H7CN": 78,
    "C3H6O": 79,
    "C4H10": 80,
    "C5H8": 81,
    "C6H6": 82,
    "CH3COCH3": 83,
    "C3H8O": 84,
    "C2H4O": 85,
    "C4H4": 86,
    "C4H6": 87,
    "C4H8": 88,
    "C5H6": 89,
    "C5H10": 90,
    "C5H12": 91,
    "C6H5OH": 92,
}


def get_hitran_gas_id(gas: str) -> int:
    """根据气体分子名称获取 HITRAN GAS_ID。

    Args:
        gas: 分子名称，例如 H2O、CO2、CH4。

    Returns:
        HITRAN 分子编号。

    Example:
        gas_id = get_hitran_gas_id("CO2")
    """
    gas: str = gas.strip().upper()

    # 遍历字典进行不区分大小写的匹配
    for name, gas_id in Hitran_GAS_ID.items():
        if name.upper() == gas:
            return gas_id

    raise ValueError(
        f"不支持的气体分子: {gas}，支持的分子有: {list(Hitran_GAS_ID.keys())}"
    )


def download_hitran(gas: str, iso_id: int, nu_min: float, nu_max: float) -> str | None:
    """下载指定气体同位素在波数区间内的 HITRAN 数据表。

    Args:
        gas: 气体分子名称。
        iso_id: 同位素编号。
        nu_min: 最小波数（cm⁻¹）。
        nu_max: 最大波数（cm⁻¹）。

    Returns:
        本地数据表名，下载失败时返回 None。

    Example:
        table_name = download_hitran("CO2", 1, 10000, 27000)
    """
    gas_id = get_hitran_gas_id(gas)

    # 统一的 HAPI 数据表命名
    table_name = f"{gas.upper()}_iso{iso_id}_{nu_min}_{nu_max}"

    # 检查本地数据表是否已经存在
    if table_name in hapi.tableList():
        return table_name

    # 下载数据
    try:
        hapi.fetch(
            table_name,
            gas_id,
            iso_id,
            nu_min,
            nu_max,
        )
        return table_name

    except Exception as e:
        print(f"下载失败: {table_name}, 原因: {e}")
        return None
