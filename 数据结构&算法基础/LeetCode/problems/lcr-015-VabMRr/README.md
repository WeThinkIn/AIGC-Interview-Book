# LCR 015. 找到字符串中所有字母异位词

[力扣中国站原题](https://leetcode.cn/problems/VabMRr/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

找出字符串中所有长度等于模式串、且字符可重排成模式串的窗口起点。

## 固定窗口比较字母频次

用两份计数表分别表示模式串和窗口。每加入一个字符，若当前跨度超过模式串长度，就删除恰好离开的字符。两表相等时记录左端点。

## 为什么成立

每次更新只改变进出窗口的两个字符。窗口尚未填满时计数总和不足，无法误报。填满后各字母数量完全一致即为所求。n、m 分别是文本和模式长度。

## Python 3 实现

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

本地通过 1 组公开输入和 90 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串 · 滑动窗口

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
