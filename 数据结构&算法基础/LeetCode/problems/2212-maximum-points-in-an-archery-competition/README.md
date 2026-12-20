# 2212. 射箭比赛中的最大得分

[力扣中国站原题](https://leetcode.cn/problems/maximum-points-in-an-archery-competition/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

已知对手在每个分区的箭数，分配同样多的箭，使自己严格领先的分区分值之和最大。

## 按总分做背包并记录获胜区域

分值之和至多六十六。用每个总分所需的最少箭数作状态，每区花费对手箭数加一，倒序更新并保存对应区域的位掩码。

## 为什么成立

赢下某区只需刚好多投一箭，更多箭不会增加得分。每区只有选与不选两种选择，倒序更新保证每区用一次。能负担的最大分数就是最优值。

## Python 3 实现

```python
class Solution:
    def maximumBobPoints(self, numArrows, aliceArrows):
        cost = [numArrows + 1] * 67
        plans = [0] * 67
        cost[0] = 0
        top = 0
        for i in range(1, 12):
            price = aliceArrows[i] + 1
            for score in range(top, -1, -1):
                if cost[score] + price < cost[score + i]:
                    cost[score + i] = cost[score] + price
                    plans[score + i] = plans[score] | (1 << i)
            top += i
        best = next(s for s in range(66, -1, -1) if cost[s] <= numArrows)
        mask = plans[best]
        ans = [(aliceArrows[i] + 1) if mask >> i & 1 else 0 for i in range(12)]
        ans[0] = numArrows - cost[best]
        return ans
```

时间为 O(r³)，r 为计分区域数，题中固定为十二，辅助空间为 O(r²)。

## 边界与验证

所有剩余箭都可以投向零分区，既保证使用总数正确，也不会改变得分。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 回溯 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
