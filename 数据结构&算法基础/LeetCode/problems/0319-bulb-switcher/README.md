# 319. 灯泡开关

[力扣中国站原题](https://leetcode.cn/problems/bulb-switcher/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/bulb-switcher/submissions/764044474/)已核对 35/35 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 33.77%。 [查看同语言对比](../../官方判题.md)

第 i 轮切换所有 i 的倍数编号的灯，求最终亮灯数。

## 统计完全平方数

把每盏灯的切换次数看作其编号的正因子个数，直接计算不超过 n 的完全平方数数量。

## 为什么成立

因子 d 与编号除以 d 的商成对出现，只有完全平方数的平方根与自身配对。因子数为奇数的灯最终亮起，数量等于 n 的整数平方根。

## Python 3 实现

```python
from math import isqrt


class Solution:
    def bulbSwitch(self, n):
        return isqrt(n)
```

时间为 O(1)，按定宽整数计，辅助空间为 O(1)。

## 边界与验证

编号从 1 开始。使用整数平方根可避免浮点开方在平方数附近的舍入误差。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

脑筋急转弯 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
