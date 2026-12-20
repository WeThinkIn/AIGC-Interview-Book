# 2172. 数组的最大与和

[力扣中国站原题](https://leetcode.cn/problems/maximum-and-sum-of-array/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

每个篮子最多放两个数，求每个数与篮子编号按位与后的总和最大值。

## 把每个篮子拆成两个位置做最小费用指派

把每个篮子展开成两个独立位置，每条边的费用取十五减按位与值。用匈牙利算法依次为每个数寻找增广路，维护行列势能、最小松弛量和前驱列。

## 为什么成立

每个可行分配都对应一次指派，总费用是 15n 减原得分。调整势能时只增加到下一条边的松弛量为零，所有边的剩余费用仍非负。沿零剩余费用边增广后，匹配费用达到势能给出的下界，虚拟列势能的相反数即最小总费用。

## Python 3 实现

```python
class Solution:
    def maximumANDSum(self, nums, numSlots):
        n = len(nums)
        m = 2 * numSlots
        u = [0] * (n + 1)
        v = [0] * (m + 1)
        match = [0] * (m + 1)
        prev = [0] * (m + 1)
        for i in range(1, n + 1):
            match[0] = i
            j = 0
            dist = [float("inf")] * (m + 1)
            used = [False] * (m + 1)
            while match[j]:
                used[j] = True
                p = match[j]
                x = nums[p - 1]
                delta = float("inf")
                for c in range(1, m + 1):
                    if used[c]:
                        continue
                    cost = 15 - (x & ((c + 1) // 2)) - u[p] - v[c]
                    if cost < dist[c]:
                        dist[c] = cost
                        prev[c] = j
                    if dist[c] < delta:
                        delta = dist[c]
                        column = c
                for c in range(m + 1):
                    if used[c]:
                        u[match[c]] += delta
                        v[c] -= delta
                    else:
                        dist[c] -= delta
                j = column
            while j:
                k = prev[j]
                match[j] = match[k]
                j = k
        return 15 * n + v[0]
```

时间为 O(n²s)，s 为篮子数，辅助空间为 O(n + s)。

## 边界与验证

每个数不超过十五。可以留下空位，同一个篮子的两个位置可以分别匹配两个数。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 动态规划 · 位掩码

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
