# 492. 构造矩形

[力扣中国站原题](https://leetcode.cn/problems/construct-the-rectangle/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/construct-the-rectangle/submissions/764052159/)已核对 52/52 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 88.41%。 [查看同语言对比](../../官方判题.md)

构造面积给定的整数长方形，要求长不小于宽并使两边差最小。

## 从整数平方根向下寻找最大因子

宽从面积的整数平方根开始逐个减小，找到首个能整除面积的值，商就是对应的长。

## 为什么成立

长不小于宽意味着宽不超过平方根。当宽增加时长随之减小，两者差距缩小，因此最大的可行宽给出最小差。

## Python 3 实现

```python
from math import isqrt


class Solution:
    def constructRectangle(self, area):
        w = isqrt(area)
        while area % w:
            w -= 1
        return [area // w, w]
```

时间为 O(√A)，A 为面积，辅助空间为 O(1)。

## 边界与验证

完全平方数应返回两条相同的边。质数最终只能使用宽一。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
