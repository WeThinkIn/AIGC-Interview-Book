# LCP 24. 数字游戏

[力扣中国站原题](https://leetcode.cn/problems/5TxKeK/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

对每个前缀，求把它改成公差为一的整数序列所需的最少单位增减数。

## 减去下标后在线维护中位数

每个值减去自己的下标，目标就变为让这些新值全部相等。用双堆保存较小与较大的一半，分别累计总和，由堆顶中位数计算两边的绝对差。

## 为什么成立

中位数最小化到所有值的绝对距离和。两边等长时与中位数相乘的项抵消，若左侧多一个元素，则在右和减左和后再加回中位数。

## Python 3 实现

```python
from heapq import heappush, heappop


class Solution:
    def numsGame(self, nums):
        low, high = [], []
        small = large = 0
        out = []
        for i, v in enumerate(nums):
            x = v - i
            if not low or x <= -low[0]:
                heappush(low, -x)
                small += x
            else:
                heappush(high, x)
                large += x
            if len(low) > len(high) + 1:
                y = -heappop(low)
                heappush(high, y)
                small -= y
                large += y
            elif len(low) < len(high):
                y = heappop(high)
                heappush(low, -y)
                large -= y
                small += y
            diff = len(low) - len(high)
            out.append((large - small - low[0] * diff) % 1000000007)
        return out
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

差值可能为负，左侧用负数实现大根堆。堆内值和累计和需保留真实大小，只对输出取模。

本地通过 3 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
