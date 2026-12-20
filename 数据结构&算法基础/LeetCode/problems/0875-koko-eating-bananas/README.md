# 875. 爱吃香蕉的珂珂

[力扣中国站原题](https://leetcode.cn/problems/koko-eating-bananas/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

每小时只能吃一堆香蕉，求能在规定小时数内吃完所有香蕉的最小整数速度。

## 二分能在时限内吃完的最小速度

总数除以总小时数向上取整给出速度下界，最大堆的数量给出上界。试验中间速度时，把各堆单独向上取整的小时数相加。

## 为什么成立

速度增大时每堆所需小时数都不增，因此可行速度构成一个连续后缀。每次保留可行后缀的第一个可能位置，最终得到最小速度。U 为最大堆大小。

## Python 3 实现

```python
class Solution:
    def minEatingSpeed(self, piles, h):
        lo = (sum(piles) + h - 1) // h
        hi = max(piles)
        while lo < hi:
            speed = (lo + hi) // 2
            hours = sum((x - 1) // speed + 1 for x in piles)
            if hours <= h:
                hi = speed
            else:
                lo = speed + 1
        return lo
```

时间为 O(n log(U+1))，辅助空间为 O(1)。

## 边界与验证

这一小时提前吃完某堆也不能改吃下一堆，必须先逐堆向上取整再相加。

本地通过 3 组公开输入和 90 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
