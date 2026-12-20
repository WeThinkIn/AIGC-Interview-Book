# 2262. 字符串的总引力

[力扣中国站原题](https://leetcode.cn/problems/total-appeal-of-a-string/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

子串引力是其中不同字符的数量，求全部非空子串的引力之和。

## 把每个字符的贡献归给子串中的首次出现

维护每个字符上一次出现位置。若当前位置是子串内第一次出现该字符，左端必须在上次位置之后且不超过当前位置，右端可以从当前位置选到末尾。

## 为什么成立

每个子串中的每种字符都唯一对应其首次出现的位置。合法左端和右端相互独立，两侧选择数相乘就得到当前位置承担的全部贡献。

## Python 3 实现

```python
class Solution:
    def appealSum(self, s):
        last = {}
        total = 0
        n = len(s)
        for i, c in enumerate(s):
            total += (i - last.get(c, -1)) * (n - i)
            last[c] = i
        return total
```

时间为 O(n)，辅助空间为 O(Σ)，Σ 为字母种数。

## 边界与验证

从未出现的字符把前一位置记为负一。重复字符仍然可以给起点更晚的子串带来新贡献。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

哈希表 · 字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
