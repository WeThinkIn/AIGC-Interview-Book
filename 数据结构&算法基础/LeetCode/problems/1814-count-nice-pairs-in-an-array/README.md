# 1814. 统计一个数组中好对子的数目

[力扣中国站原题](https://leetcode.cn/problems/count-nice-pairs-in-an-array/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

统计两个位置的原数分别加上对方的反转数后相等的下标对。

## 按原数减反转数分组计数

对每个值求它与十进制反转结果的差，按差值统计频次，每组贡献从中任选两个下标的组合数。

## 为什么成立

把相等关系中的两项移到各自一侧，恰好得到两个差值相等。每对合法下标只在一个差值组中出现。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def countNicePairs(self, nums):
        counts = Counter(x - int(str(x)[::-1]) for x in nums)
        return sum(c * (c - 1) // 2 for c in counts.values()) % 1000000007
```

时间为 O(nD) 期望，D 为最大位数，辅助空间为 O(n+D)。

## 边界与验证

反转后产生的前导零自然忽略。相同数字在不同位置可共同成对。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 数学 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
