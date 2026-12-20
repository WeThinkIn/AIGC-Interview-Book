# 2208. 将数组和减半的最少操作次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-operations-to-halve-array-sum/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

每次把一个正数减为原来的一半，求让总和至少减少一半所需的最少步数。

## 最大堆逐次取得最高减量

把数值统一乘二的二十五次幂以便精确平分。用负数堆每次取当前最大值，减半后放回，并从尚需减少的总量中扣掉本次减量。

## 为什么成立

每个数能贡献的减量构成逐次减半的序列。堆顶始终给出所有序列中尚未取走的最大减量，前 t 次所取减量之和最大。把每个数都减半一次就足够，因此至多需要 n 步。

## Python 3 实现

```python
from heapq import heapify, heapreplace


class Solution:
    def halveArray(self, nums):
        q = [-(x << 25) for x in nums]
        heapify(q)
        left = -sum(q) // 2
        steps = 0
        while left > 0:
            part = q[0] // 2
            heapreplace(q, part)
            left += part
            steps += 1
        return steps
```

时间为 O(n log(n+1))，辅助空间为 O(n)。

## 边界与验证

达标前最大值大于原平均值的一半，至少大于 0.5。初值至多一千万，连续二十五次减半后已小于 0.5，故固定缩放能保证每次平分精确。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
