# 1478. 安排邮筒

[力扣中国站原题](https://leetcode.cn/problems/allocate-mailboxes/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

沿街安置 k 个邮筒，使所有房屋到最近邮筒的距离总和最小。

## 中位数区间代价与分治优化分组

按位置排序后每个邮筒服务一段连续房屋。用两端距离加内层代价预处理区间中位数成本，逐层按邮筒数量计算最小前缀费用，分治寻找最后一段起点。

## 为什么成立

一段房屋到中位数的距离和等于首尾配对距离之和。向右新增房屋的成本增量等于新位置减去旧段的上中位数。左端右移，上中位数不会变小，增量就不会变大。因此较晚的切点一旦严格更优，右端继续右移也不会再输给较早的切点。取最左最优切点可以保证其单调，允许按中点答案划分搜索范围。

## Python 3 实现

```python
class Solution:
    def minDistance(self, houses, k):
        houses.sort()
        n = len(houses)
        if k == n:
            return 0
        cost = [[0] * n for _ in range(n)]
        for l in range(n - 2, -1, -1):
            for r in range(l + 1, n):
                cost[l][r] = houses[r] - houses[l] + cost[l + 1][r - 1]
        old = [0] + [float("inf")] * n
        for bins in range(1, k + 1):
            new = [float("inf")] * (n + 1)

            def fill(l, r, a, b):
                if l > r:
                    return
                i = (l + r) // 2
                v, j = min(
                    (old[x] + cost[x][i - 1], x) for x in range(a, min(i - 1, b) + 1)
                )
                new[i] = v
                fill(l, i - 1, a, j)
                fill(i + 1, r, j, b)

            fill(bins, n - k + bins, bins - 1, n - k + bins - 1)
            old = new
        return old[n]
```

时间为 O(n²+kn log n)，辅助空间为 O(n²)。

## 边界与验证

偶数段内两个中位数之间的任意位置皆可。每个邮筒至少留一所房屋，因此要为剩余邮筒预留位置。

本地通过 2 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学 · 动态规划 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
