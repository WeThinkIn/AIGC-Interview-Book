# 1465. 切割后面积最大的蛋糕

[力扣中国站原题](https://leetcode.cn/problems/maximum-area-of-a-piece-of-cake-after-horizontal-and-vertical-cuts/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

根据给定水平和竖直切线切开蛋糕，求最大矩形面积对指定模数的余数。

## 独立求水平和竖直切线的最大间隔

两个方向分别排序，连同蛋糕边缘计算相邻切线间距，取最大的高与最大的宽相乘。

## 为什么成立

任意水平带与任意竖直带都相交成一块矩形，高和宽因而能独立取最大值。

## Python 3 实现

```python
class Solution:
    def maxArea(self, h, w, horizontalCuts, verticalCuts):
        def gap(length, cuts):
            cuts.sort()
            ans = prev = 0
            for x in cuts:
                ans = max(ans, x - prev)
                prev = x
            return max(ans, length - prev)

        return gap(h, horizontalCuts) * gap(w, verticalCuts) % 1000000007
```

时间为 O(p log p+q log q)，辅助空间为 O(max(p,q))，由排序使用。

## 边界与验证

两端边界也可能围出最大块。应在最终乘法后取模，排序会改变切线数组的顺序。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
