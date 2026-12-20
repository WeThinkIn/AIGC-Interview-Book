# 2300. 咒语和药水的成功对数

[力扣中国站原题](https://leetcode.cn/problems/successful-pairs-of-spells-and-potions/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

对每个咒语统计与它的强度乘积达到指定阈值的药水数。

## 将乘积下界转换为药水强度的二分边界

把药水强度排序。固定咒语后，用整数向上取整算出最小可行药水强度，二分找到第一个满足条件的位置，再计算后缀长度。

## 为什么成立

咒语强度为正，乘积随药水强度单调递增或相等。阈值整除并向上取整后得到等价条件，故有序后缀恰好包含所有有效药水。

## Python 3 实现

```python
from bisect import bisect_left


class Solution:
    def successfulPairs(self, spells, potions, success):
        potions.sort()
        n = len(potions)
        return [n - bisect_left(potions, (success + x - 1) // x) for x in spells]
```

时间为 O((m + n) log(m+1))，m 为药水数，辅助空间为 O(m)，来自排序，不计输出。

## 边界与验证

乘积恰等于阈值也算成功。药水可重复，咒语保持原来的查询次序。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针 · 二分查找 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
