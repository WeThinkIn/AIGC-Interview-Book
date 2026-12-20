# 1768. 交替合并字符串

[力扣中国站原题](https://leetcode.cn/problems/merge-strings-alternately/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

从第一个串起交替追加字符，较长串剩余的字符顺序追加到末尾。

## 按对应下标交替取字符

同步取两串对应位置，将先耗尽的一侧用空串补齐，按先左后右的顺序拼接。

## 为什么成立

每个下标的字符只出现一次，空串不会产生额外字符，因此共同部分交替，剩余部分顺序不变。

## Python 3 实现

```python
from itertools import zip_longest


class Solution:
    def mergeAlternately(self, word1, word2):
        return "".join(a + b for a, b in zip_longest(word1, word2, fillvalue=""))
```

时间为 O(m+n)，辅助空间为 O(m+n)，含拼接缓存。

## 边界与验证

较长的串可能在任一侧，长度相同时没有尾部。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

双指针 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
