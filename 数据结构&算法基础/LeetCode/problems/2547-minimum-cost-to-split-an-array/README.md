# 2547. 拆分数组的最小代价

[力扣中国站原题](https://leetcode.cn/problems/minimum-cost-to-split-an-array/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

把数组分段，每段收固定费用 k，并按段内所有重复元素的总出现次数加收费用，求最低总代价。

## 按上两次出现的位置更新末段代价

线段树的一片叶子代表一种末段起点，保存前缀最优值、固定费用与末段重复费用之和。扩展右端时加入一个新起点，再按新数最近两次出现的位置对旧起点分段加价。

## 为什么成立

若末段此前已有一个同值数，本次同时计入两项。已有至少两个时只新增一项，尚未出现则不加价。这三类起点各自连续，更新完后全局最小值就是当前前缀的最优代价。

## Python 3 实现

```python
class Solution:
    def minCost(self, nums, k):
        n = len(nums)
        last = [-1] * n
        prev = [-1] * n
        inf = n * (k + 1) + 1
        low = [inf] * (4 * n)
        tag = [0] * (4 * n)

        def add(a, b, v, i=1, l=0, r=n - 1):
            if a <= l and r <= b:
                low[i] += v
                tag[i] += v
                return
            m = (l + r) // 2
            if a <= m:
                add(a, b, v, i * 2, l, m)
            if b > m:
                add(a, b, v, i * 2 + 1, m + 1, r)
            low[i] = tag[i] + min(low[i * 2], low[i * 2 + 1])

        best = 0
        for j, x in enumerate(nums):
            add(j, j, best + k - inf)
            if last[x] >= 0:
                add(prev[x] + 1, last[x], 2)
            if prev[x] >= 0:
                add(0, prev[x], 1)
            prev[x], last[x] = last[x], j
            best = low[1]
        return best
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

未启用的起点先放一个大于任何可行代价的值。区间加法留在公共祖先，向上重算时将它加回一次即可。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 动态规划 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
