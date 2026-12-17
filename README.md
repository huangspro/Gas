# Gas

基于 HITRAN 数据的红外气体吸收光谱模拟与浓度反演项目。

## 结构

- `src/domain/`：气体、光源、吸收池、传感器与数据集
- `src/experiment/`：算法与评估流程
- `src/utils/`：数学、光谱重建、可视化与单位定义
- `test/`：测试与可视化结果生成
- `data/`：HITRAN 数据与可视化输出

## 运行

```bash
python -m pytest test
```
