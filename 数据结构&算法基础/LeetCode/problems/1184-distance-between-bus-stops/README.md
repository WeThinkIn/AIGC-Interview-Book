# 1184. 公交站间的距离

[力扣中国站原题](https://leetcode.cn/problems/distance-between-bus-stops/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

公交站成环，相邻站点之间有给定距离，求两站之间可双向乘坐的最短路程。

## 比较环上两条相反方向的弧长

将较小下标放在前面，累加从它走到另一站所经过的路段长度，用全环总长减去这一部分得到反向长度。

## 为什么成立

路段长度非负，绕行一整圈不会更短。两站间只有两条不重复绕行的路线，正好把整个环分为两部分。

## Python 3 实现

```python
class Solution:
    def distanceBetweenBusStops(self, distance, start, destination):
        if start > destination:
            start, destination = destination, start
        clock = sum(distance[i] for i in range(start, destination))
        return min(clock, sum(distance) - clock)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

两站相同应返回零。终点下标对应的出发路段不属于第一条弧。

本地通过 3 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
