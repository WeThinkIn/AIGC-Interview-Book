# 709. 转换成小写字母

[力扣中国站原题](https://leetcode.cn/problems/to-lower-case/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/to-lower-case/submissions/764154446/)已核对 114/114 个用例。运行时间 0 ms，击败 **100.00%**，内存 18.9 MB，击败 98.09%。 [查看同语言对比](../../官方判题.md)

把字符串中的大写字母转换为小写。

## 按 ASCII 规则统一大小写

使用字符串的小写转换，保留原来已经小写的字母、数字和符号。

## 为什么成立

输入仅包含可打印的 ASCII 字符，因此每个大写字母都有唯一的小写对应，其他字符的映射不变。

## Python 3 实现

```python
class Solution:
    def toLowerCase(self, s):
        return s.lower()
```

时间为 O(n)，辅助空间为 O(1)，不计输出。

## 边界与验证

若自行做位运算必须先检查字母范围，否则可能意外改动标点。

本地通过 3 组公开输入和 45 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
