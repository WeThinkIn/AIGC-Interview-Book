# 2087. 网格图中机器人回家的最小代价

[力扣中国站原题](https://leetcode.cn/problems/minimum-cost-homecoming-of-a-robot-in-a-grid/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

网格内上下移动按进入行收费，左右移动按进入列收费，求到达目标的最小费用。

## 独立累加进入目标行列所必经的费用

先按行方向累加从起点下一行直到目标行的费用，再同样累加所有必经列费用。

## 为什么成立

到目标必须至少一次进入起点与终点之间的每个相应行和列。收费非负，沿两方向单调移动恰好各进入一次，无需绕行。

## Python 3 实现

```python
class Solution:
    def minCost(self, startPos, homePos, rowCosts, colCosts):
        def travel(a, b, cost):
            step = 1 if b > a else -1
            return sum(cost[i] for i in range(a + step, b + step, step))

        return travel(startPos[0], homePos[0], rowCosts) + travel(
            startPos[1], homePos[1], colCosts
        )
```

时间为 O(Δr+Δc+1)，辅助空间为 O(1)。

## 边界与验证

起点本身不收费，目标行列计入。某一维不动时对应步数为零。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
