# 1725. 可以形成最大正方形的矩形数目

[力扣中国站原题](https://leetcode.cn/problems/number-of-rectangles-that-can-form-the-largest-square/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

统计能切出全局最大正方形的矩形个数。

## 统计所有矩形短边的最大值及重数

把矩形较短的一边作为候选边长。遇到更长的候选时重置计数，相等时累加。

## 为什么成立

切出的正方形受两条边共同限制，且以短边为边长一定能切出。最大短边的出现次数就是答案。

## Python 3 实现

```python
class Solution:
    def countGoodRectangles(self, rectangles):
        best = count = 0
        for a, b in rectangles:
            side = min(a, b)
            if side > best:
                best, count = side, 1
            elif side == best:
                count += 1
        return count
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

不同的长边不影响能否切出同样大的正方形。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
