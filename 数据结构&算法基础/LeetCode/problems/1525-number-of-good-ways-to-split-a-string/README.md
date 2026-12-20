# 1525. 字符串的好分割数目

[力扣中国站原题](https://leetcode.cn/problems/number-of-good-ways-to-split-a-string/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

统计把字符串切成两段非空部分，且两段不同字符数量相同的切法。

## 排序首次与末次出现的边界事件

把切点从左向右移动。越过一个字符的首次位置后，左边种类增加一。越过其末次位置后，右边种类减少一。把两类位置一起排序。

## 为什么成立

起始左减右的种类差为负 u，每个事件让差值加一。恰好经过前 u 个事件时差为零，因此合法切点数就是中间相邻两个事件的位置差。

## Python 3 实现

```python
class Solution:
    def numSplits(self, s):
        first = {}
        last = {}
        for i, c in enumerate(s):
            if c not in first:
                first[c] = i
            last[c] = i
        events = sorted([*first.values(), *last.values()])
        k = len(first)
        return events[k] - events[k - 1]
```

时间为 O(n+u log u)，u 为不同字母数，辅助空间为 O(u)。

## 边界与验证

只出现一次的字母会在同一位置触发两件事。如果差值直接跳过零，两个中位事件重合，结果为零。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 哈希表 · 字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
