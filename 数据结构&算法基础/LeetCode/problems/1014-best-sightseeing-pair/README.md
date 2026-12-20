# 1014. 最佳观光组合

[力扣中国站原题](https://leetcode.cn/problems/best-sightseeing-pair/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1001-1100.md)

从两个不同景点中选择一对，最大化评分之和减去下标距离。

## 将观光得分拆成左右独立项

把 i<j 时的分数拆为 values[i]+i 与 values[j]−j。扫描右端点时保留此前最大的左端贡献。

## 为什么成立

对固定右端点，左端能产生的最优贡献与右端无关。按顺序枚举每个右端点后，全局最优组合必被覆盖。

## Python 3 实现

```python
class Solution:
    def maxScoreSightseeingPair(self, values):
        prev = values[0]
        ans = 0
        for j in range(1, len(values)):
            v = values[j]
            ans = max(ans, prev + v - j)
            prev = max(prev, v + j)
        return ans
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

先计算答案再加入当前左端贡献，避免一个景点与自身配对。评分至少为一，相邻景点可得到正分。

本地通过 2 组公开输入和 72 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
