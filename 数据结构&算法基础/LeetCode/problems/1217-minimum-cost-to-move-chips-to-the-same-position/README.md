# 1217. 玩筹码

[力扣中国站原题](https://leetcode.cn/problems/minimum-cost-to-move-chips-to-the-same-position/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

筹码移动两格免费，移动一格花费一，求把所有筹码移到同一位置的最低代价。

## 按坐标奇偶分成两个免费可达集合

统计位于奇数位置的筹码数，另一个组的数量由总数减去它得到，返回较小组的数量。

## 为什么成立

任意相同奇偶性的位置都能只靠两格移动到达。不同奇偶性之间至少要一次付费，且一次就够。目标选在较大组可最小化付费枚数。

## Python 3 实现

```python
class Solution:
    def minCostToMoveChips(self, position):
        odd = sum(x & 1 for x in position)
        return min(odd, len(position) - odd)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

相同坐标上的多个筹码需要分别计数。只有一种奇偶性时费用为零。

本地通过 3 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
