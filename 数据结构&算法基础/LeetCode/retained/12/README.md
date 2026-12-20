# 12. 整数转罗马数字

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/12/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 从大到小扣除罗马数值

把 CM、CD、XC、XL、IX 和 IV 当作独立单位放入降序表。每次取当前单位能表示的最大数量，余数必小于这个单位。合法范围为 1 到 3999，表长和输出长度都有界，时间与辅助空间均为 O(1)。

该 Python 3 版本已通过 3 组公开样例和 3999 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class Solution:
    def intToRoman(self, num: int) -> str:
        out = []
        for value, symbol in (
            (1000, "M"),
            (900, "CM"),
            (500, "D"),
            (400, "CD"),
            (100, "C"),
            (90, "XC"),
            (50, "L"),
            (40, "XL"),
            (10, "X"),
            (9, "IX"),
            (5, "V"),
            (4, "IV"),
            (1, "I"),
        ):
            if num >= value:
                count, num = divmod(num, value)
                out.append(symbol * count)
                if not num:
                    break
        return "".join(out)
```
