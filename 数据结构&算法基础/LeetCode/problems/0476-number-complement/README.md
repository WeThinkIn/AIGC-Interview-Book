# 476. 数字的补数

[力扣中国站原题](https://leetcode.cn/problems/number-complement/) · 简单 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0401-0500.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/number-complement/submissions/764147228/)已核对 154/154 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 43.38%。 [查看同语言对比](../../官方判题.md)

翻转正整数二进制表示的全部有效位，返回所得数。

## 用有效位宽构造全一掩码

先得到有效位数 w，将一左移 w 位再减一生成 w 个低位均为一的掩码，最后与原数异或。

## 为什么成立

有效范围内与一异或会反转该位，范围外与零异或保持为零，恰好只取有效位的补数。

## Python 3 实现

```python
class Solution:
    def findComplement(self, num):
        return ((1 << num.bit_length()) - 1) ^ num
```

时间为 O(1)，按题设定宽整数计，辅助空间为 O(1)。

## 对照实现 · 从同位宽的全一整数中做减法

由最高位的位置确定有效宽度，构造该宽度内的最大整数，再减去原值。

被减数中每个有效位都是 1。逐位减去原值时不会借位，差恰好在每个有效位取反。

时间为 O(1)，固定字长，辅助空间为 O(1)。二的整数次幂会变成低位全部为 1 的数。若原数的每一位都是 1，答案为零。

```python
class Solution:
    def findComplement(self, num):
        return (1 << num.bit_length()) - 1 - num
```

## 边界与验证

输入保证为正。直接对 Python 整数按位取反会引入无限符号扩展。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

位运算

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
