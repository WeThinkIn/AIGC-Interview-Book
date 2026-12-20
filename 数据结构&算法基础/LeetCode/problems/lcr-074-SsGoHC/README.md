# LCR 074. 合并区间

[力扣中国站原题](https://leetcode.cn/problems/SsGoHC/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

将所有重叠的闭区间合并，使结果区间互不重叠且覆盖范围保持不变。

## 按左端排序后只与最后一段比较

先按起点排序。下一段起点大于最后一段终点时新开一段，否则将终点更新为两者较大者。

## 为什么成立

后续起点单调不减。某个区间一旦与当前段分离，它之前的所有已完成区间都不可能再与新输入相交，因此只需检查最后一段。

## Python 3 实现

```python
class Solution:
    def merge(self, intervals: list[list[int]]) -> list[list[int]]:
        intervals.sort()
        result = []
        for start, end in intervals:
            if not result or start > result[-1][1]:
                result.append([start, end])
            elif end > result[-1][1]:
                result[-1][1] = end
        return result
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

闭区间 [1,4] 和 [4,7] 共享端点，应合为一段。排序会改变输入次序，Python 排序还会使用临时空间。

本地通过 1 组公开输入和 90 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
