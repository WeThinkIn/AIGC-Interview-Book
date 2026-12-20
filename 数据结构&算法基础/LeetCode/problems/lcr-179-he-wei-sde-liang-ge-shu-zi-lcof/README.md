# LCR 179. 查找总价格为目标值的两个商品

[力扣中国站原题](https://leetcode.cn/problems/he-wei-sde-liang-ge-shu-zi-lcof/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

从非递减的商品价格中选择两件，使价格之和等于目标，并返回两件商品的价格。

## 用左右价格夹住目标总额

比较剩余最便宜和最贵两件商品的总价。偏低时排除左端，偏高时排除右端。

## 为什么成立

由于剩余价格已经排好序，偏低时任何更便宜的组合都无法让左端达到目标，偏高时右端也无法与其余商品配对。

## Python 3 实现

```python
class Solution:
    def twoSum(self, price, target):
        i, j = 0, len(price) - 1
        while i < j:
            total = price[i] + price[j]
            if total == target:
                return [price[i], price[j]]
            if total < target:
                i += 1
            else:
                j -= 1
        return []
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

结果为两个价格值。同价商品可以同时选择，但要来自两个不同位置。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
