# 409. 最长回文串

[力扣中国站原题](https://leetcode.cn/problems/longest-palindrome/) · 简单 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0401-0500.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/longest-palindrome/submissions/764159774/)已核对 98/98 个用例。运行时间 1 ms，击败 **62.62%**，内存 18.9 MB，击败 99.14%。 [查看同语言对比](../../官方判题.md)

给定字符集合，求通过任意重排可以构成的最长回文串长度。

## 给至多一种奇数频次保留中心位

统计出现次数为奇数的字符种类。若不止一种，就从每种多余的奇数频次里各舍去一个字符。

## 为什么成立

回文串的非中心位置成对出现，因而至多有一种字符保留奇数个。扣除这些多余字符后，剩余字符按对称位置放置必然可行。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def longestPalindrome(self, s):
        odd = sum(v & 1 for v in Counter(s).values())
        return len(s) - max(0, odd - 1)
```

时间为 O(n)，辅助空间为 O(Σ)，Σ 为可用字符种类数。

## 对照实现 · 对有限字符集直接计算奇数频次

收集出现过的字母，分别调用字符串计数函数，统计出现次数为奇数的字母有几种。

每种字母都可拿出偶数部分放在回文两端。每个奇数频次还剩一个字符，其中最多选一个放在中心。

时间为 O(nu)，u 为不同字母数，至多五十二，辅助空间为 O(u)。大小写视为不同字母。如果没有奇数频次，不应额外添一个中心。

```python
class Solution:
    def longestPalindrome(self, s):
        odd = sum(s.count(c) % 2 for c in set(s))
        return len(s) - odd + bool(odd)
```

## 边界与验证

区分大小写。所有频次都是偶数时全部都能使用。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

贪心 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
