# 1288. 删除被覆盖区间

[力扣中国站原题](https://leetcode.cn/problems/remove-covered-intervals/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

删除所有被其他区间完整覆盖的区间，求剩下的数量。

## 同起点时先看右端点更远的区间

按起点升序、终点降序排列，扫描时记录此前见过的最大终点。如果当前终点没有超过它，这段已经被覆盖。

## 为什么成立

之前区间起点都不大于当前起点，故只需检查它们中最大的终点。以后只有同起点区间可能反过来覆盖当前区间，而降序排列已经排除了这种情况。

## Python 3 实现

```python
class Solution:
    def removeCoveredIntervals(self, intervals):
        right = -1
        total = 0
        for a, b in sorted(intervals, key=lambda pair: (pair[0], -pair[1])):
            if b > right:
                right = b
                total += 1
        return total
```

时间为 O(n log n)，辅助空间为 O(n) 排序空间。

## 边界与验证

同起点时若按终点升序排列，短区间会先被误计。题目保证各区间互不相同。

本地通过 2 组公开输入和 42 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
