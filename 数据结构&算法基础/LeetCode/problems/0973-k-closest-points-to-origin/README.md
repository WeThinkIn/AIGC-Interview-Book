# 973. 最接近原点的 K 个点

[力扣中国站原题](https://leetcode.cn/problems/k-closest-points-to-origin/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0901-1000.md)

从二维点集中返回到原点欧氏距离最小的 k 个点。

## 用定长堆按距离平方选取最近点

用横纵坐标平方和作为比较键，调用定长堆选择最小的 k 项。

## 为什么成立

平方根在非负区间单调递增，按距离平方排序不会改变最近点集合。在已处理前缀中只保留最小的 k 项，任何已淘汰的点都不可能进入最终结果。

## Python 3 实现

```python
from heapq import nsmallest


class Solution:
    def kClosest(self, points, k):
        return nsmallest(k, points, key=lambda p: p[0] * p[0] + p[1] * p[1])
```

时间为 O(n log(k+1))，辅助空间为 O(k)。

## 边界与验证

坐标可为负数，平方和用整数计算。k 等于点数时可直接选取全部元素。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

几何 · 数组 · 数学 · 分治

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
