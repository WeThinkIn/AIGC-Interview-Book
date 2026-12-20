# 2250. 统计包含每个点的矩形数目

[力扣中国站原题](https://leetcode.cn/problems/count-number-of-rectangles-containing-each-point/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

若矩形左下角都在原点，求每个给定点被多少个矩形覆盖，边界也算覆盖。

## 按矩形高度分桶后对宽度做二分

将相同高度的矩形宽度放进同一桶并排序。查询时只访问高度至少为点纵坐标的桶，二分出每个桶中宽度不小于横坐标的数量。

## 为什么成立

点属于矩形恰好要求宽和高分别不小于两个坐标。选桶满足高度条件，桶内的有序后缀满足宽度条件，各桶之间没有重复。

## Python 3 实现

```python
from bisect import bisect_left


class Solution:
    def countRectangles(self, rectangles, points):
        buckets = [[] for _ in range(101)]
        for w, h in rectangles:
            buckets[h].append(w)
        for widths in buckets:
            widths.sort()
        result = []
        for x, y in points:
            count = 0
            for h in range(y, 101):
                widths = buckets[h]
                count += len(widths) - bisect_left(widths, x)
            result.append(count)
        return result
```

时间为 O(n log(n+1) + qH log(n+1))，H 为一百，辅助空间为 O(n + H)。

## 边界与验证

边界点也在矩形内，因此二分要找首个大于等于横坐标的宽度。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树状数组 · 数组 · 哈希表 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
