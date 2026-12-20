# 2558. 从数量最多的堆取走礼物

[力扣中国站原题](https://leetcode.cn/problems/take-gifts-from-the-richest-pile/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

每秒选择礼物最多的一堆，只留下其数量的平方根向下取整，求最终总量。

## 用堆反复缩小最大的一堆

存入数量的负数建堆，每一步把堆顶替换为对应整数平方根的负数。

## 为什么成立

堆顶始终代表剩余数量最大的一堆。相同大小的堆选择哪一个都得到相同的数量分布。

## Python 3 实现

```python
from heapq import heapify, heapreplace
from math import isqrt


class Solution:
    def pickGifts(self, gifts, k):
        q = [-v for v in gifts]
        heapify(q)
        for _ in range(k):
            if q[0] == -1:
                break
            heapreplace(q, -isqrt(-q[0]))
        return -sum(q)
```

时间为 O(n+k log n)，辅助空间为 O(n)。

## 边界与验证

最大一堆仅剩一个时，后续操作不会改变总量。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 模拟 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
