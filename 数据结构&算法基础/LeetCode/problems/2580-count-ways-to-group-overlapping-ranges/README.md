# 2580. 统计将重叠区间合并成组的方案数

[力扣中国站原题](https://leetcode.cn/problems/count-ways-to-group-overlapping-ranges/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

把若干闭区间分配到两个有标号的组，要求任意重叠区间同组，求方案数。

## 统计重叠关系的连通分量

按左端排序，记录当前连通块的最远右端。新区间起点严格越过该端点时开启新块。

## 为什么成立

同一块内的重叠链强制所有区间归入同一组。不同块之间互不影响，每块都有两种独立选择。

## Python 3 实现

```python
class Solution:
    def countWays(self, ranges):
        ranges.sort()
        end = -1
        parts = 0
        for l, r in ranges:
            if l > end:
                parts += 1
            if r > end:
                end = r
        return pow(2, parts, 1000000007)
```

时间为 O(n log n)，辅助空间为 O(n)，来自排序。

## 边界与验证

端点相等也算相交。所有区间可以都在同一个组。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
