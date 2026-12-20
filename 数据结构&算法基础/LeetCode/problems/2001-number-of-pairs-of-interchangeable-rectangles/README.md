# 2001. 可互换矩形的组数

[力扣中国站原题](https://leetcode.cn/problems/number-of-pairs-of-interchangeable-rectangles/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

统计宽高比相等的无序矩形对数。

## 约分后用宽高比统计相同矩形

每个矩形的宽和高同时除以两者的最大公约数，用所得整数对作为键，累计此前同键的数量。

## 为什么成立

最简正分数表示唯一，两个矩形的键相同当且仅当比例相同。每个合法对只在处理靠后矩形时计入一次。

## Python 3 实现

```python
from math import gcd
from collections import defaultdict


class Solution:
    def interchangeableRectangles(self, rectangles):
        seen = defaultdict(int)
        ans = 0
        for w, h in rectangles:
            g = gcd(w, h)
            ratio = w // g, h // g
            ans += seen[ratio]
            seen[ratio] += 1
        return ans
```

时间为 O(n log U) 期望，U 为最大边长，辅助空间为 O(n)。

## 边界与验证

宽高不互换。使用整数对可以避免浮点精度问题。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 数学 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
