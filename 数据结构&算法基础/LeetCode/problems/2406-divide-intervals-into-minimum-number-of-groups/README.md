# 2406. 将区间分为最少组数

[力扣中国站原题](https://leetcode.cn/problems/divide-intervals-into-minimum-number-of-groups/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

将闭区间分到若干组，组内任意两个区间不能相交，求最小组数。

## 分别排序开始和结束时刻，复用最早结束的组

把起点和终点分别排序。顺次处理起点，指向最早尚未复用的终点。只有起点严格晚于该终点时才复用一组，否则就增加一组。

## 为什么成立

已处理 i 个起点且开了 g 组，说明已经复用了 i−g 个终点。若下一个终点还没过去，所有 g 组都和新区间相交，必须增加组。否则已有空位，直接复用不会影响后面的分配。

## Python 3 实现

```python
class Solution:
    def minGroups(self, intervals):
        starts = sorted(l for l, r in intervals)
        ends = sorted(r for l, r in intervals)
        groups = 0
        for i, x in enumerate(starts):
            if x <= ends[i - groups]:
                groups += 1
        return groups
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

区间两端都算覆盖，同一时刻开始和结束的两个区间不能分到同一组。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 双指针 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
