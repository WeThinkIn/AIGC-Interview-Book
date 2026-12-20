# 1734. 解码异或后的排列

[力扣中国站原题](https://leetcode.cn/problems/decode-xored-permutation/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

给出奇数长度排列的相邻异或值，恢复从一到 n 的原排列。

## 以奇下标编码消去首项以外的元素

一到 n 的异或每四个成组抵消，奇数 n 的总异或随余数取零或一。依次异或下标为一、三、五的编码直至末尾，得到首项，再向右解码。

## 为什么成立

奇下标编码把首项之外的偶数个位置恰好分为不重叠的相邻对。与总异或合并后它们各出现两次而抵消，首项唯一确定，其余项也就依次确定。

## Python 3 实现

```python
from itertools import accumulate
from operator import xor


class Solution:
    def decode(self, encoded):
        n = len(encoded) + 1
        first = 0 if n % 4 == 3 else 1
        for i in range(1, n - 1, 2):
            first ^= encoded[i]
        return list(accumulate(encoded, xor, initial=first))
```

时间为 O(n)，辅助空间为 O(1)，不计输出。

## 边界与验证

下标从零开始。n 除以四余一时总异或为一，余三时为零。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
