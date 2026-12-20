# 312. 戳气球

[力扣中国站原题](https://leetcode.cn/problems/burst-balloons/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/burst-balloons/submissions/764044254/)已核对 73/73 个用例。运行时间 1069 ms，击败 **99.52%**，内存 21.9 MB，击败 61.99%。 [查看同语言对比](../../官方判题.md)

每戳破一个气球可获得它与当前左右邻居数值的乘积，求最大总收益。

## 枚举开区间内最后戳破的气球

先移除零值气球，在两端补一。令 dp[i][j] 表示保留两个端点时戳完中间气球的最大收益，枚举最后被戳的 k，合并两侧区间和最后一步的乘积。

## 为什么成立

最后一步时 k 的邻居必为固定端点。在此之前 k 将两侧分开，因此两边最优收益可独立取得。数值均非负，零值提前移除不会降低其他步骤的收益。

## Python 3 实现

```python
class Solution:
    def maxCoins(self, nums):
        a = [1] + [x for x in nums if x] + [1]
        n = len(a)
        dp = [[0] * n for _ in range(n)]
        for i in range(n - 3, -1, -1):
            row = dp[i]
            for j in range(i + 2, n):
                factor = a[i] * a[j]
                best = 0
                for k in range(i + 1, j):
                    coins = row[k] + dp[k][j] + factor * a[k]
                    if coins > best:
                        best = coins
                row[j] = best
        return dp[0][-1]
```

时间为 O(n³)，辅助空间为 O(n²)。

## 边界与验证

空区间收益为零。左端点递减、右端点递增可保证两个较小区间都已计算。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
