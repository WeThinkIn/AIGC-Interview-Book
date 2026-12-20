# 2215. 找出两数组的不同

[力扣中国站原题](https://leetcode.cn/problems/find-the-difference-of-two-arrays/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

列出只在第一个数组出现的不同数字，以及只在第二个数组出现的不同数字。

## 分别求两个集合的差集

把两边分别转换成集合，先做左侧减右侧，再做右侧减左侧，分别转回列表。

## 为什么成立

集合消去重数，差集恰好保留属于一侧且不属于另一侧的元素。两个方向的差集依次对应题目要求的两个结果。

## Python 3 实现

```python
class Solution:
    def findDifference(self, nums1, nums2):
        a, b = set(nums1), set(nums2)
        return [list(a - b), list(b - a)]
```

时间为 O(n + m)，辅助空间为 O(n + m)。

## 边界与验证

输出内部顺序不限。即便一个差集为空，也要保留对应的空列表。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
