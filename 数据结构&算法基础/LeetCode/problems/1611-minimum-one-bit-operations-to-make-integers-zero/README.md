# 1611. 使整数变为 0 的最少操作次数

[力扣中国站原题](https://leetcode.cn/problems/minimum-one-bit-operations-to-make-integers-zero/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

每步可以翻转最低位，或在受限低位模式下翻转更高位，求把整数变为零的最少步数。

## 把合法翻转路径还原为格雷码序号

把输入视为反射格雷码，连续与它所有右移后的值异或，得到它在从零开始的格雷码序列中的下标。

## 为什么成立

格雷码 g(i)=i 异或 (i 右移一位)。相邻序号只翻转由进位决定的一位，该位下方恰满足题设模式。任一非零状态除最低位外只能再翻转最低置位的上一位，恰好是格雷序列中的另一个邻居，因此不能跳过中间状态。逆变换的连续异或会消去成对的右移项。

## Python 3 实现

```python
class Solution:
    def minimumOneBitOperations(self, n):
        rank = 0
        while n:
            rank ^= n
            n >>= 1
        return rank
```

时间为 O(log(n+2))，辅助空间为 O(1)。

## 边界与验证

零的序号为零。格雷码的下标可能大于输入数值，不能按普通二进制置位数计步。

本地通过 2 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 递归 · 记忆化 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
