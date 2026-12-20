# 342. 4的幂

[力扣中国站原题](https://leetcode.cn/problems/power-of-four/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/power-of-four/submissions/764045282/)已核对 1063/1063 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 84.29%。 [查看同语言对比](../../官方判题.md)

判断给定整数是否为 4 的非负整数次幂。

## 结合单置位与模三余数

先验证 n 是 2 的幂，再检查模三余数是否为一。

## 为什么成立

2 模三等于负一，所以 2 的幂在指数为偶数时模三余一，在奇数时余二。偶数次的二次幂恰好可以写成四的幂。

## Python 3 实现

```python
class Solution:
    def isPowerOfFour(self, n):
        return n > 0 and (n & (n - 1)) == 0 and n % 3 == 1
```

时间为 O(1)，按题设定宽整数计，辅助空间为 O(1)。

## 边界与验证

必须先判定只有一位为 1。单独检查余数会接受 7 等不合法值。

本地通过 3 组公开输入和 91 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

位运算 · 递归 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
