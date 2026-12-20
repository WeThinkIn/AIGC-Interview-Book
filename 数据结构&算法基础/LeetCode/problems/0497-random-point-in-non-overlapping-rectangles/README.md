# 497. 非重叠矩形中的随机点

[力扣中国站原题](https://leetcode.cn/problems/random-point-in-non-overlapping-rectangles/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/random-point-in-non-overlapping-rectangles/submissions/764052453/)已核对 35/35 个用例。运行时间 20 ms，击败 **89.09%**，内存 22.5 MB，击败 81.82%。 [查看同语言对比](../../官方判题.md)

从多个互不相交的轴对齐矩形里，等概率选取一个包含边界在内的整数格点。

## 将不相交矩形中的整数点连续编号

按矩形计算格点数的前缀和，均匀抽取一个从零开始的总编号。二分定位矩形后，减去之前矩形的点数，再按本矩形的宽度做整除和取余。

## 为什么成立

不相交条件使每个整数点都拥有唯一编号。总编号均匀，解码后所有格点也等概率，矩形大小的影响已包含在编号区间的长度中。

## Python 3 实现

```python
from bisect import bisect_right
from random import randrange


class Solution:
    def __init__(self, rects):
        self.rects = rects
        self.ends = []
        total = 0
        for x, y, u, v in rects:
            total += (u - x + 1) * (v - y + 1)
            self.ends.append(total)

    def pick(self):
        ticket = randrange(self.ends[-1])
        i = bisect_right(self.ends, ticket)
        if i:
            ticket -= self.ends[i - 1]
        x, y, u, v = self.rects[i]
        row, col = divmod(ticket, u - x + 1)
        return [x + col, y + row]
```

时间为 构造 O(n)，抽样 O(log n)，辅助空间为 O(n)。

## 边界与验证

两端坐标都算在内，宽和高都要加一。前缀和是右侧开区间端点，编号等于端点时应归入下一段。

本地通过 1 组公开输入和 46 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

水塘抽样 · 数组 · 数学 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
