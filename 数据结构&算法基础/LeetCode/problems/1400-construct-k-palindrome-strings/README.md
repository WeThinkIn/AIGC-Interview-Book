# 1400. 构造 K 个回文字符串

[力扣中国站原题](https://leetcode.cn/problems/construct-k-palindrome-strings/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

判断能否把全部字符重新排列成恰好 k 个非空回文串。

## 用奇频字符数和总长度夹住可行范围

统计出现次数为奇数的字符种类，再检查它不超过 k，且 k 不超过字符串总长。

## 为什么成立

每个奇频字符至少要占用一个回文中心。把这些字符分别作中心，将剩余字符成对放在两侧。若还要增加串数，就从长度至少二的回文里取出一个字符单独成串。奇长取中心，偶长任取一个，余下字符总能重排成回文。因此能一直拆到每个字符各自成串。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def canConstruct(self, s, k):
        return k <= len(s) and sum(v & 1 for v in Counter(s).values()) <= k
```

时间为 O(n)，辅助空间为 O(1)，固定字母表。

## 边界与验证

全部频次为偶数时可先构成一个偶长回文。要求所有回文非空，所以 k 不能超过总字符数。

本地通过 3 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 哈希表 · 字符串 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
