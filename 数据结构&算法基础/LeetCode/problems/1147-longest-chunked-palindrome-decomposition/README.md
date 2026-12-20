# 1147. 段式回文

[力扣中国站原题](https://leetcode.cn/problems/longest-chunked-palindrome-decomposition/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

把字符串从两端分成对称相等的片段序列，求最多片段数。

## 从两端取最短的相同非空片段

在剩余字符串两侧逐步加长候选片段，找到最短的相同前后缀后同时取走，再处理内部。

## 为什么成立

若某个最优方案用了更长的相同外块，该外块自身也有这个最短公共边界。最短边界不会在块内重叠，否则会产生更短边界。因此可将外块按此边界继续对称拆开，选择最短不会减少段数。

## Python 3 实现

```python
class Solution:
    def longestDecomposition(self, text):
        i, j = 0, len(text)
        ans = 0
        while i < j:
            for k in range(1, (j - i) // 2 + 1):
                if text[i : i + k] == text[j - k : j]:
                    ans += 2
                    i += k
                    j -= k
                    break
            else:
                return ans + 1
        return ans
```

时间为 最坏 O(n²)，计入字符串切片与比较，辅助空间为 O(n)。

## 边界与验证

没有可取的非空对称片段时，剩余整段只能作中心。全部取完则没有中心段。

本地通过 3 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 双指针 · 字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
