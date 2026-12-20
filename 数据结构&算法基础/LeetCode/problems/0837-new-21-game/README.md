# 837. 新 21 点

[力扣中国站原题](https://leetcode.cn/problems/new-21-game/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

从零分开始随机加分，到达 k 后停止，求结束时不超过 n 的概率。

## 从终局向前维护概率窗口和

已停牌的分数按是否不超过 n 记为一或零。未停牌时的概率等于后续 maxPts 个分数的平均概率。从 k−1 向零倒推，用滑动和维护平均值的分子。

## 为什么成立

每次加分独立等概率，按第一次抽取的点数分类即可得到后续概率平均值。向前移动一个分数时只增加左侧一项、移除右侧一项，故每个状态只需常数时间。

## Python 3 实现

```python
class Solution:
    def new21Game(self, n, k, maxPts):
        if k == 0 or n >= k - 1 + maxPts:
            return 1.0
        dp = [0.0] * k
        window = n - k + 1
        for i in range(k - 1, -1, -1):
            value = window / maxPts
            dp[i] = value
            j = i + maxPts
            window += value - (dp[j] if j < k else float(j <= n))
        return dp[0]
```

时间为 O(k)，辅助空间为 O(k)。

## 边界与验证

不必抽牌或最大终局分也不超限时直接返回一。窗口离开的分数若已停牌，按边界直接判断。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学 · 动态规划 · 滑动窗口 · 概率与统计

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
