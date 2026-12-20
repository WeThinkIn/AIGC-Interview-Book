# 784. 字母大小写全排列

[力扣中国站原题](https://leetcode.cn/problems/letter-case-permutation/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

把字符串中每个英文字母独立切换大小写，返回所有可能字符串。

## 对各位置的候选字符求笛卡尔积

每个字母的位置保存原字符和大小写转换后的字符，数字只有自己一个候选。用 product 依次取出完整组合，每次只拼接一次最终字符串。

## 为什么成立

含 k 个字母的字符串恰好有 2ᵏ 种选择。每个组合独立指定所有位置，每个合法结果也能唯一还原出对应的选择，因此没有重复和遗漏。

## Python 3 实现

```python
from itertools import product


class Solution:
    def letterCasePermutation(self, s):
        choices = [(c, c.swapcase()) if c.isalpha() else (c,) for c in s]
        return ["".join(parts) for parts in product(*choices)]
```

时间为 O(n·2ᵏ)，辅助空间为 O(n) 不计结果。

## 边界与验证

数字不分大小写，对数字保留两种形式会生成重复结果。收集全部字符串需要与输出规模相当的时间。

本地通过 2 组公开输入和 46 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 字符串 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
