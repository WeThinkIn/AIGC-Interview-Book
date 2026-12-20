# 395. 至少有 K 个重复字符的最长子串

[力扣中国站原题](https://leetcode.cn/problems/longest-substring-with-at-least-k-repeating-characters/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/longest-substring-with-at-least-k-repeating-characters/submissions/764047454/)已核对 38/38 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 87.76%。 [查看同语言对比](../../官方判题.md)

求最长连续子串长度，使其中每种字符的出现次数都至少为 k。

## 按出现不足 k 次的字符分治

找到当前字符串里总出现次数小于 k 的任意字母，用它把字符串切成若干段，分段递归并取最大值。找不到这种字母时整段都合法。

## 为什么成立

在当前区间里已不足 k 次的字符，在任一子区间内也不会变多。因此合法解不能跨过该字母，必然完全落在某个分段中。

## Python 3 实现

```python
class Solution:
    def longestSubstring(self, s, k):
        def longest(text):
            if len(text) < k:
                return 0
            for c in set(text):
                if text.count(c) < k:
                    return max(longest(part) for part in text.split(c))
            return len(text)

        return longest(s)
```

时间为 O(Σ²n)，Σ 至多为 26，辅助空间为 O(Σn)，包含递归切片。

## 边界与验证

每一层至少排除一种字母，递归深度由字母表限定。短于 k 的子串直接返回零。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

哈希表 · 字符串 · 分治 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
