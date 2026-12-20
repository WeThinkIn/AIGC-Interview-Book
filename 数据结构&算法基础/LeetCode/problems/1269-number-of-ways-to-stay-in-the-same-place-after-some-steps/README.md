# 1269. 停在原地的方案数

[力扣中国站原题](https://leetcode.cn/problems/number-of-ways-to-stay-in-the-same-place-after-some-steps/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

从下标零出发，每步可左移、右移或不动，求恰好走 s 步后回到零的方案数。

## 按剩余步数缩小可返回的状态范围

用一行数组保存每个位置的到达次数，下一行由自身及左右相邻三项相加。只访问能在已走步数内到达且能在剩余步数内回到零的位置。

## 为什么成立

到下标 j 至少需要 j 步，返回还需 j 步，因此不可能经过 s/2 以外的位置。每条合法路径最后一步的来源互斥，三项相加不会重计。

## Python 3 实现

```python
class Solution:
    def numWays(self, steps, arrLen):
        mod = 10**9 + 7
        limit = min(arrLen, steps // 2 + 1)
        dp = [1] + [0] * limit
        for i in range(1, steps + 1):
            nxt = [0] * (limit + 1)
            for j in range(min(limit, i + 1, steps - i + 1)):
                nxt[j] = (dp[j - 1] + dp[j] + dp[j + 1]) % mod
            dp = nxt
        return dp[0]
```

时间为 O(s·min(n,s+1))，辅助空间为 O(min(n,s+1))。

## 边界与验证

n 是数组长度。数组末尾额外保留一个零，既作为右侧哨兵，也使位置零读取的负下标恰好为零。

本地通过 3 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
