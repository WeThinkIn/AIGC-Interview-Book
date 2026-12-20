# 1840. 最高建筑高度

[力扣中国站原题](https://leetcode.cn/problems/maximum-building-height/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

首栋楼高为零，相邻楼高差至多一，部分楼另有限高，求能建出的最高楼高度。

## 双向收紧限制点并计算区间峰高

补齐首尾限制后先从左向右传播高度上限，再逆向传播。相邻两个收紧的限制点距离 d、高度 a 和 b，区间峰高为 (a+b+d) 整除二。

## 为什么成立

各限制点以斜率一向两侧传播约束，双向扫描得到每个限制点受所有已知上限约束后的最高值。区间内左右上界的较小值形成可实现的屋脊，在交点附近取整达到最高。

## Python 3 实现

```python
class Solution:
    def maxBuilding(self, n, restrictions):
        bounds = [[1, 0]] + sorted([i, h] for i, h in restrictions)
        if bounds[-1][0] != n:
            bounds.append([n, n - 1])
        for j in range(1, len(bounds)):
            i, h = bounds[j - 1]
            bounds[j][1] = min(bounds[j][1], h + bounds[j][0] - i)
        ans = 0
        for j in range(len(bounds) - 2, -1, -1):
            x, a = bounds[j]
            y, b = bounds[j + 1]
            a = min(a, b + y - x)
            bounds[j][1] = a
            ans = max(ans, (a + b + y - x) // 2)
        return ans
```

时间为 O(r log(r+1))，r 为限制数，辅助空间为 O(r)。

## 边界与验证

没有额外限制时可从零逐栋升到 n−1。若末栋已有限制，不重复加入。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
