# 1397. 找到所有好字符串

[力扣中国站原题](https://leetcode.cn/problems/find-all-good-strings/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

统计长度为 n、字典序位于两个给定字符串之间且不含指定禁串的小写字符串数。

## 用 KMP 自动机统计字典序边界以内的合法后缀

用当前后缀匹配禁串前缀的长度作为状态，为每个字母预计算转移。再按剩余长度计算从每个状态出发的合法补全数，依次统计严格小于上下界的合法串。

## 为什么成立

任意严格小于边界的字符串有唯一的首个较小字符。此前保持相同前缀，在这一位枚举更小字符并累加其后缀补全数，恰能计数一次。匹配完整禁串的状态补全数为零。

## Python 3 实现

```python
class Solution:
    def findGoodStrings(self, n, s1, s2, evil):
        mod = 1000000007
        m = len(evil)
        pi = [0] * m
        trans = []
        for i, ch in enumerate(evil):
            c = ord(ch) - 97
            row = trans[pi[i - 1]].copy() if i else [0] * 26
            if i:
                pi[i] = row[c]
            row[c] = i + 1
            trans.append(row)
        ways = [[1] * m + [0]]
        for l in range(n):
            prev = ways[-1]
            ways.append([sum(prev[j] for j in row) % mod for row in trans] + [0])

        def less(s):
            ans = state = 0
            for i, ch in enumerate(s):
                c = ord(ch) - 97
                row = trans[state]
                rem = ways[n - i - 1]
                ans += sum(rem[j] for j in row[:c])
                state = row[c]
                if state == m:
                    break
            return ans

        return (less(s2) - less(s1) + int(evil not in s2)) % mod
```

时间为 O(26nm)，m 为禁串长度，辅助空间为 O((n+26)m)。

## 边界与验证

两次严格小于的计数相减后已包含合法下界，但还需单独补入合法上界。匹配状态回退要保留禁串自重叠的部分。

本地通过 3 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 动态规划 · 字符串匹配

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
