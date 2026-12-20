# 44. 通配符匹配

[力扣中国站原题](https://leetcode.cn/problems/wildcard-matching/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/wildcard-matching/submissions/764034047/)已核对 1812/1812 个用例。运行时间 9 ms，击败 **83.46%**，内存 19.1 MB，击败 89.37%。 [查看同语言对比](../../官方判题.md)

问号匹配一个字符，星号独立匹配任意长度的字符，判断能否覆盖整个文本。

## 失配时让最近的星号再多吸收一个字符

遇到星号先让它匹配空串，同时记录模式位置和文本位置。发生冲突时，把最近星号覆盖的右端向后移一格，重新尝试星号后的固定片段。

## 为什么成立

两个星号之间的片段一旦找到最早的匹配，越早结束就给下一个星号留下越多可用字符。任何更晚的结束都可以让下一个星号吸收多出的部分，所以无需回溯到更早的星号。

## Python 3 实现

```python
class Solution:
    def isMatch(self, s: str, p: str) -> bool:
        i = j = 0
        star = -1
        start = 0
        while i < len(s):
            if j < len(p) and (p[j] == "?" or p[j] == s[i]):
                i += 1
                j += 1
            elif j < len(p) and p[j] == "*":
                star, start = j, i
                j += 1
            elif star != -1:
                start += 1
                i, j = start, star + 1
            else:
                return False
        while j < len(p) and p[j] == "*":
            j += 1
        return j == len(p)
```

时间为 最坏 O(mn + m + n)，辅助空间为 O(1)。

## 边界与验证

文本用完时，剩余模式必须全是星号。长重复前缀加末位失配会让同一片段被反复扫描，因此最坏时间不能写成线性。

本地通过 3 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

贪心 · 递归 · 字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
