# 939. 最小面积矩形

[力扣中国站原题](https://leetcode.cn/problems/minimum-area-rectangle/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

从给定点中选出轴对齐矩形的四个角，求最小面积。

## 记录相同边上一次出现的坐标

沿不同坐标较多的轴分组，依次扫描每组中另一坐标的所有点对。若之前存在同一对端点高度，就计算与最近一组组成的面积。

## 为什么成立

相同高度的两条平行边唯一确定一个矩形。边长固定时，最近的一条同长同高边一定使另一边最短。

## Python 3 实现

```python
from collections import defaultdict
from itertools import combinations


class Solution:
    def minAreaRect(self, points):
        rows = defaultdict(list)
        if len({x for x, y in points}) >= len({y for x, y in points}):
            for x, y in points:
                rows[x].append(y)
        else:
            for x, y in points:
                rows[y].append(x)
        last = {}
        ans = float("inf")
        for x in sorted(rows):
            for y, z in combinations(sorted(rows[x]), 2):
                key = (y, z)
                if key in last:
                    ans = min(ans, (x - last[key]) * (z - y))
                last[key] = x
        return 0 if ans == float("inf") else ans
```

时间为 O(n²)，辅助空间为 O(n²)。

## 边界与验证

点互不相同，扫描可对调两轴以减少同组点对。没有矩形返回零。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

几何 · 数组 · 哈希表 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
