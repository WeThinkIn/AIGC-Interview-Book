# 2358. 分组的最大数量

[力扣中国站原题](https://leetcode.cn/problems/maximum-number-of-groups-entering-a-competition/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

把学生分组，使每组人数和成绩总和都严格大于前一组，求最多能分几组。

## 用三角数上界直接求最大组数

若有 k 组，至少要有一加到 k 这么多学生。对三角数不等式取整数平方根，求可容纳的最大 k。

## 为什么成立

人数严格递增要求各组至少依次有一至 k 人。按成绩升序后按这些人数连续分组，后一组每个对应成绩都不低于前一组，又多一个正成绩，故总分也严格增加。余下学生并入最后一组即可。

## Python 3 实现

```python
from math import isqrt


class Solution:
    def maximumGroups(self, grades):
        return (isqrt(8 * len(grades) + 1) - 1) // 2
```

时间为 O(1)，按题设整数范围，辅助空间为 O(1)。

## 边界与验证

即使所有人成绩都相同，人数增加仍能让总分增加。整数平方根避免边界舍入误差。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 数学 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
