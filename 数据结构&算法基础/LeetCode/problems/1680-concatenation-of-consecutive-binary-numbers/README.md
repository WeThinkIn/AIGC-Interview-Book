# 1680. 连接连续二进制数字

[力扣中国站原题](https://leetcode.cn/problems/concatenation-of-consecutive-binary-numbers/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1601-1700.md)

将一到 n 的二进制表示依次连接，返回结果对指定模数的余数。

## 按当前整数的位长左移并追加

把前缀对应的整数左移当前数的有效位数，再加当前值，随后立刻取模。

## 为什么成立

在二进制末尾预留若干位等价于乘对应的二次幂。模运算与乘加相容，因此每轮只保存余数不会影响最终结果。

## Python 3 实现

```python
class Solution:
    def concatenatedBinary(self, n):
        mod = 1000000007
        value = 0
        for i in range(1, n + 1):
            value = ((value << i.bit_length()) + i) % mod
        return value
```

时间为 O(n)，按题设固定字长，辅助空间为 O(1)。

## 边界与验证

遇到二的整数次幂时位长增加一，直接取位长可以避免手工维护边界。

本地通过 3 组公开输入和 66 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数学 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
