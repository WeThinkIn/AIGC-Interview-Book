# 1431. 拥有最多糖果的孩子

[力扣中国站原题](https://leetcode.cn/problems/kids-with-the-greatest-number-of-candies/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

依次假设把所有额外糖果交给某个孩子，判断他能否拥有最多糖果。

## 与原来的最多糖果数比较

预先找出原数组的最大值。每次只需判断当前孩子增加后的数量能否达到该值。

## 为什么成立

其他孩子的数量不变。如果当前孩子本来就是最大者，加糖后自然仍为最大者，否则必须达到原最大值。

## Python 3 实现

```python
class Solution:
    def kidsWithCandies(self, candies, extraCandies):
        peak = max(candies)
        return [x + extraCandies >= peak for x in candies]
```

时间为 O(n)，辅助空间为 O(1)，不含输出。

## 边界与验证

允许并列第一。每次分配都是独立假设。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
