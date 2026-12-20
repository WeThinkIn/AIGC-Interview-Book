# 38. 外观数列

[力扣中国站原题](https://leetcode.cn/problems/count-and-say/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/count-and-say/submissions/764033889/)已核对 30/30 个用例。运行时间 11 ms，击败 **32.43%**，内存 19.5 MB，击败 5.07%。 [查看同语言对比](../../官方判题.md)

从字符串 1 出发，重复用连续数字的个数和数字本身描述前一项，求第 n 项。

## 依次编码连续相同的数字

用 groupby 划分相邻且相等的字符。按出现顺序向片段列表追加这一段的长度和数字，然后一次性连接。

## 为什么成立

每个位置只属于一个极大的连续段。按顺序连接所有段的描述正是下一项定义，重复 n−1 次得到目标。

## Python 3 实现

```python
from itertools import groupby


class Solution:
    def countAndSay(self, n: int) -> str:
        text = "1"
        for _ in range(n - 1):
            parts = []
            for digit, run in groupby(text):
                parts.append(str(len(list(run))))
                parts.append(digit)
            text = "".join(parts)
        return text
```

时间为 O(各轮字符串长度之和)，辅助空间为 O(最长一轮的字符串长度)。

## 对照实现 · 按连续段批量编码

正则的内层分组记录该段首字符，回引只接收和它相同的后续字符。外层分组保存整个连续段。

贪婪重复在第一个不同的字符处停止。各段按原顺序覆盖整项，每段只输出一次长度与字符，因此每轮都恰好生成下一项。

时间为 O(各项长度之和)，辅助空间为 O(最长项长度)。n 等于一时直接返回初值。批量匹配会暂存所有连续段。

```python
import re


class Solution:
    def countAndSay(self, n):
        term = "1"
        runs = re.compile(r"((.)\2*)")
        for _ in range(1, n):
            term = "".join(str(len(run)) + digit for run, digit in runs.findall(term))
        return term
```

## 边界与验证

相同字符若被其他字符隔开，要分别计数。例如 1211 的开头与结尾两段 1 不能合并。

本地通过 2 组公开输入和 30 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
