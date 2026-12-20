# 1046. 最后一块石头的重量

[力扣中国站原题](https://leetcode.cn/problems/last-stone-weight/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

每次取最重的两块石头，等重时同时消失，否则留下重量差，求最后的重量。

## 用最大堆维护每次最重的两块石头

取负后放进最小堆。连续取出两个堆顶，若重量不同就把差的相反数放回。

## 为什么成立

负值越小代表原重量越大，因此选出的始终是当前规定的两块。更新后的堆精确表示下一轮剩余石头。

## Python 3 实现

```python
from heapq import heapify, heappop, heappush


class Solution:
    def lastStoneWeight(self, stones):
        q = [-x for x in stones]
        heapify(q)
        while len(q) > 1:
            a = heappop(q)
            b = heappop(q)
            if a != b:
                heappush(q, a - b)
        return -q[0] if q else 0
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

没有石头时返回零。每次至少减少一块，循环一定结束。

本地通过 2 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
