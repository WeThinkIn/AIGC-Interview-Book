# 1547. 切棍子的最小成本

[力扣中国站原题](https://leetcode.cn/problems/minimum-cost-to-cut-a-stick/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

在指定位置逐次切断木棍，每次支付当前这段木棍的长度，求最低总费用。

## 区间动态规划配合 Knuth 最优切点界

区间第一刀的费用固定为两端距离，切开后左右问题独立。按长度递增计算区间代价，并用相邻子区间的最优切点限定搜索范围。

## 为什么成立

区间长度随包含关系单调，且对有序四端点满足四边形不等式的等号条件。因此 Knuth 优化成立，最左最优切点介于去掉右端与去掉左端时的最优切点之间。相同区间长度的搜索跨度可相消，总时间为平方级。

## Python 3 实现

```python
class Solution:
    def minCost(self, n, cuts):
        pts = [0] + sorted(cuts) + [n]
        m = len(pts)
        dp = [[0] * m for _ in range(m)]
        opt = [[0] * m for _ in range(m)]
        for i in range(m - 1):
            opt[i][i + 1] = i + 1
        for w in range(2, m):
            for i in range(m - w):
                j = i + w
                l = max(i + 1, opt[i][j - 1])
                r = min(j - 1, opt[i + 1][j])
                val, k = min((dp[i][k] + dp[k][j], k) for k in range(l, r + 1))
                dp[i][j] = val + pts[j] - pts[i]
                opt[i][j] = k
        return dp[0][-1]
```

时间为 O(q²)，q 为切点数，辅助空间为 O(q²)。

## 边界与验证

木棍两端也应作为边界加入。有且仅有一个内部切点时只支付一次整段长度。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
