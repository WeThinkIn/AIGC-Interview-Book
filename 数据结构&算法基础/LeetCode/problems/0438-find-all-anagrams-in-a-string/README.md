# 438. 找到字符串中所有字母异位词

[中国站原题](https://leetcode.cn/problems/find-all-anagrams-in-a-string/) · 滑动窗口 · 中等 · [Python 3 源码](solution.py) · [题单](../../README.md)

[本题判题记录](https://leetcode.cn/problems/find-all-anagrams-in-a-string/submissions/764027206/)已核对 66/66 个用例。运行时间 22 ms，击败 **94.39%**，内存 19.5 MB，击败 70.99%。 [查看同语言对比](../../官方判题.md)

找出字符串中所有长度等于模式串、且字符可重排成模式串的窗口起点。

## 固定窗口比较字母频次

用两份计数表分别表示模式串和窗口。每加入一个字符，若当前跨度超过模式串长度，就删除恰好离开的字符。两表相等时记录左端点。

## 为什么成立

每次更新只改变进出窗口的两个字符。窗口尚未填满时计数总和不足，无法误报。填满后各字母数量完全一致即为所求。n、m 分别是文本和模式长度。

## Python 3

```python
class Solution:
    def findAnagrams(self, s: str, p: str) -> list[int]:
        k = len(p)
        if len(s) < k:
            return []
        want = [0] * 26
        window = [0] * 26
        for ch in p:
            want[ord(ch) - 97] += 1
        result = []
        for i, ch in enumerate(s):
            window[ord(ch) - 97] += 1
            if i >= k:
                window[ord(s[i - k]) - 97] -= 1
            if window == want:
                result.append(i - k + 1)
        return result
```

时间为 O(26n + m)，辅助空间为 O(26)。

## 边界与验证

起点可能重叠。例如 abab 和 ab 的三个起点都应保留。模式比文本长时直接返回空表。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 无重复字符的最长子串](../0003-longest-substring-without-repeating-characters/README.md) · [下一题 · 和为 K 的子数组](../0560-subarray-sum-equals-k/README.md)
