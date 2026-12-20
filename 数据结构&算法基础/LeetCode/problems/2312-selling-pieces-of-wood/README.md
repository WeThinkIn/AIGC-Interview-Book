# 2312. 卖木头块

[力扣中国站原题](https://leetcode.cn/problems/selling-pieces-of-wood/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

一块木材可按整条水平线或竖直线切割，不能旋转，求出售所得的最大总价。

## 枚举第一刀切在哪里

用高和宽作为状态，先登记不切直接出售的价格。再按尺寸从小到大，分别尝试横切和竖切，并把两块的最优价格相加。

## 为什么成立

任何非空切割方案都有第一刀，分出的两块可独立切割或出售。所有第一刀方向和位置都被考虑，且交换两块次序不影响收益，故每个方向只需枚举到一半。

## Python 3 实现

```python
class Solution:
    def sellingWood(self, m, n, prices):
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        for h, w, v in prices:
            dp[h][w] = v
        for h in range(1, m + 1):
            row = dp[h]
            for w in range(1, n + 1):
                best = row[w]
                for r in range(1, h // 2 + 1):
                    cand = dp[r][w] + dp[h - r][w]
                    if cand > best:
                        best = cand
                for c in range(1, w // 2 + 1):
                    cand = row[c] + row[w - c]
                    if cand > best:
                        best = cand
                row[w] = best
        return dp[m][n]
```

时间为 O(mn(m+n) + p)，p 为报价数，辅助空间为 O(mn)。

## 边界与验证

没有报价的尺寸可以不卖，初值为零。同一尺寸可反复出售，高宽互换后的报价不能混用。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

记忆化 · 数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
