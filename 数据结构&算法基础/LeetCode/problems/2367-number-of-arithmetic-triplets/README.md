# 2367. 等差三元组的数目

[力扣中国站原题](https://leetcode.cn/problems/number-of-arithmetic-triplets/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

在严格递增数组里统计公差为指定正数的三元组。

## 固定三元组首项并查询另外两项

把全部元素放入集合，依次以每个数为首项，检查它加一次和两次公差的结果是否都出现。

## 为什么成立

首项和公差唯一确定后两项，严格递增又保证它们的位置一定在首项之后且顺序正确。每个三元组只会由自己的首项被统计。

## Python 3 实现

```python
class Solution:
    def arithmeticTriplets(self, nums, diff):
        values = set(nums)
        return sum(x + diff in values and x + 2 * diff in values for x in nums)
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

公差为正且元素无重复，不需要处理相同下标或重数。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 双指针 · 枚举

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
