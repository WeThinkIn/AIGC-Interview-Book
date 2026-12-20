# 854. 相似度为 K 的字符串

[力扣中国站原题](https://leetcode.cn/problems/k-similar-strings/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

求把两个字母异位词变成相同字符串的最少位置交换数。

## 优先修复第一个错位并缓存剩余排列

找到第一个不匹配的位置，只考虑把它需要的字符从另一个错位处换来。若一对位置可以同时归位，直接采用这一交换。

## 为什么成立

给重复字符选择一个到目标位置的对应关系后，交换次数等于错位环长度之和减去环数。任一环都能先把指定位置换对再缩短一格。两个位置恰好互补时可以单独组成二元环，把其余部分重接不会减少环数。

## Python 3 实现

```python
from functools import cache


class Solution:
    def kSimilarity(self, s1, s2):
        @cache
        def swaps(s):
            if s == s2:
                return 0
            i = next(i for i, c in enumerate(s) if c != s2[i])
            answer = len(s)
            for j in range(i + 1, len(s)):
                if s[j] == s2[i] and s[j] != s2[j]:
                    new = s[:i] + s[j] + s[i + 1 : j] + s[i] + s[j + 1 :]
                    v = 1 + swaps(new)
                    if s[i] == s2[j]:
                        return v
                    answer = min(answer, v)
            return answer

        return swaps(s1)
```

时间为 O(n²S)，S 为实际访问的排列状态数，辅助空间为 O(nS)。

## 边界与验证

跳过已经正确的位置，避免把它们重新打乱。缓存按完整字符串区分不同的剩余排列。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

广度优先搜索 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
