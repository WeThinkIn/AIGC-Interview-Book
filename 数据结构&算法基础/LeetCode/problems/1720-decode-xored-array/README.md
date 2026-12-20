# 1720. 解码异或后的数组

[力扣中国站原题](https://leetcode.cn/problems/decode-xored-array/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

已知原数组首项和每对相邻元素的异或值，恢复原数组。

## 以首项为起点累积异或

把首项作为初值，每读到一个编码值就与刚恢复的数异或并输出。

## 为什么成立

任意数和自身异或为零。当前项与它和下一项的异或结果再异或，消去当前项，恰好留下下一项。

## Python 3 实现

```python
from itertools import accumulate
from operator import xor


class Solution:
    def decode(self, encoded, first):
        return list(accumulate(encoded, xor, initial=first))
```

时间为 O(n)，辅助空间为 O(1)，不计输出。

## 边界与验证

结果比编码多一项，首项等于零时也要保留。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
