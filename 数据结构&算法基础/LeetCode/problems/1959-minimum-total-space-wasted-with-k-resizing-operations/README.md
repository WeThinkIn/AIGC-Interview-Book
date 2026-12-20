# 1959. K 次调整数组大小浪费的最小总空间

[力扣中国站原题](https://leetcode.cn/problems/minimum-total-space-wasted-with-k-resizing-operations/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

动态数组最多可调整 k 次容量，求满足每个时刻需求时的最小累计浪费。

## 按最后一次容量调整的位置划分连续段

将时间轴划成 k+1 个固定容量段。按段数滚动递推，枚举最后一段起点时向左维护本段最大需求，用段长乘最大需求得到分配总量。

## 为什么成立

固定一段后容量取需求最大值最省，增加切点不会增加分配量，因此使用恰好 k+1 段也能达到允许更少段时的最优值。对所有末段起点取最小值，再扣除不变的总需求即可。

## Python 3 实现

```python
class Solution:
    def minSpaceWastedKResizing(self, nums, k):
        n = len(nums)
        if k >= n - 1:
            return 0
        inf = float("inf")
        dp = [0] + [inf] * n
        for g in range(1, k + 2):
            cur = [inf] * (n + 1)
            for end in range(g, n + 1):
                peak = 0
                best = inf
                for start in range(end - 1, g - 2, -1):
                    if nums[start] > peak:
                        peak = nums[start]
                    cost = dp[start] + (end - start) * peak
                    if cost < best:
                        best = cost
                cur[end] = best
            dp = cur
        return dp[n] - sum(nums)
```

时间为 O((k+1)n²)，辅助空间为 O(n)。

## 边界与验证

初始容量选择免费。若每个时刻都能单独成段，浪费为零。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
