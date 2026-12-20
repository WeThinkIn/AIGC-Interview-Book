# 467. 环绕字符串中唯一的子字符串

[力扣中国站原题](https://leetcode.cn/problems/unique-substrings-in-wraparound-string/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/unique-substrings-in-wraparound-string/submissions/764051050/)已核对 82/82 个用例。运行时间 17 ms，击败 **100.00%**，内存 19.4 MB，击败 17.09%。 [查看同语言对比](../../官方判题.md)

求输入中有多少种不同子串也出现在无限循环的小写字母表中。

## 按结尾字母统计最长环形连续段

扫描时记录当前连续后缀长度，若下一字母不是按字母表循环的后继就重置为一。按末尾字母保存历史最大长度。

## 为什么成立

合法串的末字母和长度唯一决定整串。以同一字母结尾的最长合法串，其每个非空后缀都可取到，故该字母贡献恰为最大长度。

## Python 3 实现

```python
class Solution:
    def findSubstringInWraproundString(self, s):
        best = [0] * 26
        prev = -2
        length = 0
        for c in s:
            x = ord(c) - 97
            length = length + 1 if x == prev + 1 or (prev == 25 and x == 0) else 1
            if length > best[x]:
                best[x] = length
            prev = x
        return sum(best)
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

z 的下一个字母是 a。相同字母结尾的重复片段只保留最长值。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
