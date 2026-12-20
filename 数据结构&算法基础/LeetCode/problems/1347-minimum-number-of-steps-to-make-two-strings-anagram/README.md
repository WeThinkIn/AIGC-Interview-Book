# 1347. 制造字母异位词的最小步骤数

[力扣中国站原题](https://leetcode.cn/problems/minimum-number-of-steps-to-make-two-strings-anagram/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

每次替换 t 的一个字母，使其成为 s 的字母异位词，求最少次数。

## 累计目标字符的正缺口

通过两个计数表相减只保留 s 比 t 多出的部分，将缺失数量相加。

## 为什么成立

一次替换最多补上一个缺失字符。两串等长，所有缺口总数等于富余字符总数，所以把每个多余字符逐一换成缺失字符就能达到下界。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def minSteps(self, s, t):
        return sum((Counter(s) - Counter(t)).values())
```

时间为 O(n)，辅助空间为 O(1)，固定字母表。

## 边界与验证

顺序并不影响异位词。正负差不能都累加，否则一次替换会被计算两遍。

本地通过 3 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
