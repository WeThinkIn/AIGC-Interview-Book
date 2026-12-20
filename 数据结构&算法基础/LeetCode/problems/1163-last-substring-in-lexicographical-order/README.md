# 1163. 按字典序排在最后的子串

[力扣中国站原题](https://leetcode.cn/problems/last-substring-in-lexicographical-order/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

从字符串的所有非空连续子串中找出字典序最大的一个。

## 比较两个后缀并跳过相同前缀覆盖的劣势起点

同起点的最长串总不小于短串，只需比较后缀。记录两个候选起点和已匹配长度，遇到不同字符后跳过较小一方的一整段起点。

## 为什么成立

相等的 k 个字符后首次出现差异，从较小一方起点到偏移 k 的每个后缀都存在对应偏移的更大后缀。跳过这段不会损失最优起点，已比较的字符可由前进距离摊销。

## Python 3 实现

```python
class Solution:
    def lastSubstring(self, s):
        i, j, k = 0, 1, 0
        n = len(s)
        while j + k < n:
            if s[i + k] == s[j + k]:
                k += 1
            elif s[i + k] < s[j + k]:
                i = max(i + k + 1, j)
                j = i + 1
                k = 0
            else:
                j += k + 1
                k = 0
        return s[i:]
```

时间为 O(n)，辅助空间为 O(1)，不含输出。

## 边界与验证

若较晚后缀先结束，它是前一后缀的真前缀，无法胜出。输入长达四十万时无需构造全部后缀。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

双指针 · 字符串 · Lyndon 分解

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
