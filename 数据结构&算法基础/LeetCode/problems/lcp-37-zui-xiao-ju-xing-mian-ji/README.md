# LCP 37. 最小矩形面积

[力扣中国站原题](https://leetcode.cn/problems/zui-xiao-ju-xing-mian-ji/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

给定正斜率直线，求包围全部有限交点的最小轴对齐矩形面积。

## 只检查相邻斜率组的极端截距

按斜率分组，各组只留最大、最小截距。对相邻的两组 a 小于 b，交点横坐标为 (截距 a−截距 b)/(b−a)。纵坐标同样对前组截距递增、后组截距递减，分别取极值即可。

## 为什么成立

跨过中间斜率时，首尾直线交点的横坐标是相邻交点横坐标按斜率差加权的平均，无法超出已有极值。把每条线改写成以 y 为自变量后，斜率是原斜率的倒数，仍保持相邻关系，纵坐标亦然。d 为斜率种数。

## Python 3 实现

```python
class Solution:
    def minRecSize(self, lines: list[list[int]]) -> float:
        limits = {}
        for slope, intercept in lines:
            lo, hi = limits.get(slope, (intercept, intercept))
            limits[slope] = min(lo, intercept), max(hi, intercept)
        if len(limits) < 2:
            return 0.0
        xmin = ymin = float("inf")
        xmax = ymax = -xmin
        slopes = sorted(limits)
        for a, b in zip(slopes, slopes[1:]):
            low_a, high_a = limits[a]
            low_b, high_b = limits[b]
            gap = b - a
            xmin = min(xmin, (low_a - high_b) / gap)
            xmax = max(xmax, (high_a - low_b) / gap)
            ymin = min(ymin, (b * low_a - a * high_b) / gap)
            ymax = max(ymax, (b * high_a - a * low_b) / gap)
        return (xmax - xmin) * (ymax - ymin)
```

时间为 O(n + d log d)，辅助空间为 O(d)。

## 边界与验证

平行线没有交点。如果所有线平行、只产生一个点或所有交点共用某个坐标，面积都是零。

本地通过 2 组公开输入和 240 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 几何 · 数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
