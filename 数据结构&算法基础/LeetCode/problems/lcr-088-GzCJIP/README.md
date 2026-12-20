# LCR 088. 使用最小花费爬楼梯

[力扣中国站原题](https://leetcode.cn/problems/GzCJIP/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

每次上一级或两级台阶，允许从前两级任选起点，求到达顶部的最小花费。

## 只保留最近两级的最低付费总额

每到一个台阶，先取前两个已付费状态中的较小者，再加上当前收费。初始化两个虚拟起点的费用都为零。

## 为什么成立

到达任一级的最后一步必然来自前两级之一。各前缀的最低花费足以决定本级答案，离开最后两级之一就能到达顶部。

## Python 3 实现

```python
class Solution:
    def minCostClimbingStairs(self, cost):
        prev, cur = 0, 0
        for x in cost:
            prev, cur = cur, min(prev, cur) + x
        return min(prev, cur)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

顶部自身不收费，最后应返回两个状态的较小值，不能要求一定踩到数组末项。

本地通过 1 组公开输入和 90 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
