# 2441. 与对应负数同时存在的最大正整数

[力扣中国站原题](https://leetcode.cn/problems/largest-positive-integer-that-exists-with-its-negative/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

在数组中找出同时存在其相反数的最大正数，若没有符合要求的数则返回负一。

## 用集合查询正数的相反数

把所有数加入集合，筛选出相反数也属于该集合的正数，取其中最大的一个。

## 为什么成立

正数和负数成对出现的充分必要条件是正数与它的相反数均能在集合中查到。每个正候选只需查询一次，最大值就是所求。

## Python 3 实现

```python
class Solution:
    def findMaxK(self, nums):
        values = set(nums)
        return max((x for x in values if x > 0 and -x in values), default=-1)
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

重复出现不会改变候选集合。没有有效正数时使用默认值负一。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 双指针 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
