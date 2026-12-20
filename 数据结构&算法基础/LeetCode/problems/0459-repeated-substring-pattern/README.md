# 459. 重复的子字符串

[力扣中国站原题](https://leetcode.cn/problems/repeated-substring-pattern/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0401-0500.md)

[本题判题记录](https://leetcode.cn/problems/repeated-substring-pattern/submissions/764050591/)已核对 134/134 个用例。运行时间 2 ms，击败 **72.95%**，内存 19 MB，击败 87.16%。 [查看同语言对比](../../官方判题.md)

判断非空串能否由一个更短的非空子串重复若干次构成。

## 在拼接串里寻找非整圈平移

拼接两份原串，从位置一开始查找原串。若在第二份串的起点之前就匹配成功，则存在非平凡的循环平移。

## 为什么成立

长度为 n 的串平移 d 位不变时，按模 n 重复走 d 步可把下标分成以 gcd(n,d) 为周期的类，同一类字符相同。反之重复串平移一个重复单元后显然不变。

## Python 3 实现

```python
class Solution:
    def repeatedSubstringPattern(self, s):
        return (s + s).find(s, 1) < len(s)
```

时间为 O(n)，按长串线性子串搜索计，辅助空间为 O(n)。

## 边界与验证

必须跳过起点零，并要求匹配位置严格小于原长度，排除两次平凡匹配。

本地通过 3 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

字符串 · 字符串匹配 · KMP 算法 · 扩展 KMP

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
