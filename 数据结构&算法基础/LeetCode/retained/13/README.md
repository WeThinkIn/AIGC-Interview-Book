# 13. 罗马数字转整数

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/13/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 先求加法和，再修正六种减法组合

合法罗马数字中，减法只能出现在 IV、IX、XL、XC、CD 和 CM 中。直接相加时，小符号比正确值多贡献了两倍，因此每次匹配减法对就扣去两倍小值。扫描次数为常数，时间 O(n)，辅助空间 O(1)。

该 Python 3 版本已通过 3 组公开样例和 3999 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class Solution:
    def romanToInt(self, s: str) -> int:
        values = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}
        total = sum(map(values.__getitem__, s))
        return (
            total
            - 2 * (s.count("IV") + s.count("IX"))
            - 20 * (s.count("XL") + s.count("XC"))
            - 200 * (s.count("CD") + s.count("CM"))
        )
```
