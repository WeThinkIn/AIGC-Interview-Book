# 2264. 字符串中最大的 3 位相同数字

[力扣中国站原题](https://leetcode.cn/problems/largest-3-same-digit-number-in-string/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

寻找由三个相同数字组成且数值最大的连续子串，没有时返回空串。

## 从大到小检查十个可能的三位串

按九到零的顺序构造每个数字重复三次的字符串，查找它是否是输入的子串，第一次命中就返回。

## 为什么成立

满足条件的字符串只有十种。三位全相同时，数值大小完全由重复的那个数字决定，因此降序首次命中必然最大。

## Python 3 实现

```python
class Solution:
    def largestGoodInteger(self, num):
        for digit in "9876543210":
            key = digit * 3
            if key in num:
                return key
        return ""
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

零零零是有效答案，需要保持字符串形式。四个连续相同数字中同样含有长度三的合法子串。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
