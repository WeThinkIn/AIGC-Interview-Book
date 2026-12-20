# 693. 交替位二进制数

[力扣中国站原题](https://leetcode.cn/problems/binary-number-with-alternating-bits/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/binary-number-with-alternating-bits/submissions/764153662/)已核对 204/204 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 85.71%。 [查看同语言对比](../../官方判题.md)

判断正整数的二进制相邻数位是否始终不同。

## 把相邻位异或转成全一判断

将 n 与右移一位的结果异或。若有效位全是一，就能通过与自身加一后的按位与得到零。

## 为什么成立

异或中的每一位都表示原数相邻两位是否不同，最高位则和补入的零比较。全一数加一只留下更高的一个一，反过来若中间存在零，进位停止后仍会保留高位的一。

## Python 3 实现

```python
class Solution:
    def hasAlternatingBits(self, n):
        x = n ^ (n >> 1)
        return (x & (x + 1)) == 0
```

时间为 O(1)，按 32 位整数，辅助空间为 O(1)。

## 边界与验证

只看正整数的有效二进制位。单独一位也满足条件。

本地通过 3 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

位运算

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
