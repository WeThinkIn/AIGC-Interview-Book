# 2434. 使用机器人打印字典序最小的字符串

[力扣中国站原题](https://leetcode.cn/problems/using-a-robot-to-print-the-lexicographically-smallest-string/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

可以把输入首字符压入临时栈，或把栈顶字符写到输出末端，求能打印出的最小字典序字符串。

## 用剩余最小字符决定何时弹出栈顶

先统计输入字符数量，每压入一个字符就更新剩余串最小字母。只要栈顶不大于剩余最小字母，就立即输出栈顶。

## 为什么成立

栈顶更大时，可以继续压入直到更小的字符到顶，先输出它必然更优。栈顶不大于未来任何字母时，推迟它不能得到更小的首字符，提前弹出还可保留后续所有压栈选择。

## Python 3 实现

```python
from collections import Counter


class Solution:
    def robotWithString(self, s):
        freq = Counter(s)
        low = 97
        stack = []
        out = []
        for c in s:
            stack.append(c)
            freq[c] -= 1
            while low <= 122 and not freq[chr(low)]:
                low += 1
            while stack and ord(stack[-1]) <= low:
                out.append(stack.pop())
        return "".join(out)
```

时间为 O(n + Σ)，辅助空间为 O(n)。

## 边界与验证

相等时也可以立即弹出。输入耗尽时用大于所有小写字母的编码作哨兵，可自动清空剩余栈。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 贪心 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
