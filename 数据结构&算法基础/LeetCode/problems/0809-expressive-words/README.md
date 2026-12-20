# 809. 情感丰富的文字

[力扣中国站原题](https://leetcode.cn/problems/expressive-words/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

统计有多少个单词能够通过扩张连续字符组得到目标字符串。

## 逐段检查可扩张的连续字符组

把目标与候选拆成字符和连续长度。两边的段数、段字符必须相同，段长要么不变，要么增大到至少三。

## 为什么成立

一次扩张不会改变段的先后顺序，改变过的段最终一定不少于三位。反过来每个满足条件的较短段都能独立扩到相应目标长度。

## Python 3 实现

```python
from itertools import groupby


class Solution:
    def expressiveWords(self, s, words):
        def groups(w):
            return [(c, sum(1 for _ in g)) for c, g in groupby(w)]

        target = groups(s)
        count = 0
        for w in words:
            parts = groups(w)
            if len(parts) == len(target) and all(
                c == d and (a == b or a >= 3 and a > b)
                for (c, a), (d, b) in zip(target, parts)
            ):
                count += 1
        return count
```

时间为 O(L)，L 为全部字符串总长度，辅助空间为 O(|s|+最长候选长度)。

## 边界与验证

不能把一位扩成两位，也不能缩短已有的段。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 双指针 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
