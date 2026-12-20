# 2032. 至少在两个数组中出现的值

[力扣中国站原题](https://leetcode.cn/problems/two-out-of-three/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

求至少出现在三个数组中的两个数组里的全部不同元素。

## 合并三组两两交集

分别将三个数组转成集合，计算三对集合的交集，再对交集求并集。

## 为什么成立

某个值满足条件，等价于至少有一对不同数组都含有该值，恰好是三个交集的并。n 表示数组总长度，u 为不同值数。

## Python 3 实现

```python
class Solution:
    def twoOutOfThree(self, nums1, nums2, nums3):
        a, b, c = set(nums1), set(nums2), set(nums3)
        return list((a & b) | (b & c) | (c & a))
```

时间为 期望 O(n)，辅助空间为 O(u)。

## 边界与验证

在同一数组中出现多次仍然只算一个来源。三个数组都含有的值也只输出一遍。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
