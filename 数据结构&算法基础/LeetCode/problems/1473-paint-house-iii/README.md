# 1473. 粉刷房子 III

[力扣中国站原题](https://leetcode.cn/problems/paint-house-iii/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

给尚未上色的房屋选择颜色，使相邻同色的连续街区恰有指定数量且费用最小。

## 用两个最小代价加速异色转移

记录各街区数和末尾颜色对应的最小费用。保持同色直接延伸，更换颜色时从少一个街区的状态里排除当前颜色，借助最小和次小值查询。

## 为什么成立

新增房屋只可能沿用末街区或新开一个街区。换色时若最小费用来自被排除的颜色，次小费用即其余颜色中的最低值。两类取小覆盖全部合法上色方案。

## Python 3 实现

```python
class Solution:
    def minCost(self, houses, cost, m, n, target):
        inf = 10**10
        prev = [[inf] * n for _ in range(target + 1)]
        for col in range(n):
            if houses[0] in (0, col + 1):
                prev[1][col] = 0 if houses[0] else cost[0][col]
        for i in range(1, m):
            cur = [[inf] * n for _ in range(target + 1)]
            colors = range(n) if not houses[i] else (houses[i] - 1,)
            for g in range(max(1, target - (m - i - 1)), min(target, i + 1) + 1):
                one = two = inf
                idx = -1
                for j, v in enumerate(prev[g - 1]):
                    if v < one:
                        one, two, idx = v, one, j
                    elif v < two:
                        two = v
                for j in colors:
                    best = min(prev[g][j], two if j == idx else one)
                    cur[g][j] = best + (0 if houses[i] else cost[i][j])
            prev = cur
        ans = min(prev[target])
        return ans if ans < inf else -1
```

时间为 O(mnT)，T 为街区目标，辅助空间为 O(nT)。

## 边界与验证

已上色的房屋只允许原颜色且费用为零。两种颜色的费用可能相同，次小值必须允许与最小值并列。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
