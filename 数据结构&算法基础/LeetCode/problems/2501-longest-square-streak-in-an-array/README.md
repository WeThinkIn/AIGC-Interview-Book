# 2501. 数组中最长的方波

[力扣中国站原题](https://leetcode.cn/problems/longest-square-streak-in-an-array/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

从数组选出若干数，排序后每项都等于前一项的平方，求长度至少为二的最长序列。

## 从没有平方根前驱的数字开始延伸

把数值去重放入集合。对每个数求整数平方根，若已有合法前驱就跳过，否则从该点不断查询它的平方并累计链长。

## 为什么成立

数值至少为二，平方后严格变大。每个正数既只有一个平方，也至多有一个正整数平方根，因此集合中的关系由互不相交的链组成，从链首遍历恰好覆盖每个数一次。

## Python 3 实现

```python
from math import isqrt


class Solution:
    def longestSquareStreak(self, nums):
        values = set(nums)
        best = 1
        for x in values:
            r = isqrt(x)
            if r * r == x and r in values:
                continue
            length = 1
            while x * x in values:
                x *= x
                length += 1
            best = max(best, length)
        return best if best > 1 else -1
```

时间为 O(n) 平均时间，按题面数值范围，辅助空间为 O(n)。

## 边界与验证

重复的同一数值无法延长平方链。最长只有一项时按题意返回负一。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 二分查找 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
