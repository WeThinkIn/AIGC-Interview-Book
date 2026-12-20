# 1985. 找出数组中的第 K 大整数

[力扣中国站原题](https://leetcode.cn/problems/find-the-kth-largest-integer-in-the-array/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

从一组可能超长且没有前导零的非负整数字符串中找第 k 大的数。

## 按数字长度和字典序排序

用字符串长度作为第一排序键、原串作为第二排序键，升序排序后读取倒数第 k 项。

## 为什么成立

没有前导零时，位数更长的非负整数更大。位数相同时由第一个不同数字的大小决定顺序，与字典序一致，因此不需要转换成大整数。

## Python 3 实现

```python
class Solution:
    def kthLargestNumber(self, nums, k):
        order = sorted(nums, key=lambda s: (len(s), s))
        return order[-k]
```

时间为 O(nL log(n+1))，L 为最长数字串长度，辅助空间为 O(n)。

## 边界与验证

重复数字在排名中分别占位，单独的零也是合法输入。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 字符串 · 分治 · 快速选择

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
