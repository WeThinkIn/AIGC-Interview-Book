# 2166. 设计位集

[力扣中国站原题](https://leetcode.cn/problems/design-bitset/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2101-2200.md)

设计一个可单点置位、清零、整体翻转并查询所有位状态的位集。

## 用全局翻转标记维护值为一的位数

用字节数组存储基础位，逻辑值等于基础位异或全局翻转标记。额外记录逻辑一的数量，输出时按当前标记把字节映射为字符。

## 为什么成立

整体取反可等价成改变每一位共用的异或标记，同时一的数量变为总位数减原数量。单点操作仅在逻辑值确实变化时调整计数，所有查询都能直接由计数得到。

## Python 3 实现

```python
class Bitset:
    def __init__(self, size):
        self.data = bytearray(size)
        self.inverted = 0
        self.ones = 0

    def fix(self, idx):
        if self.data[idx] == self.inverted:
            self.data[idx] ^= 1
            self.ones += 1

    def unfix(self, idx):
        if self.data[idx] != self.inverted:
            self.data[idx] ^= 1
            self.ones -= 1

    def flip(self):
        self.inverted ^= 1
        self.ones = len(self.data) - self.ones

    def all(self):
        return self.ones == len(self.data)

    def one(self):
        return self.ones > 0

    def count(self):
        return self.ones

    def toString(self):
        table = b"10" if self.inverted else b"01"
        return self.data.translate(table + bytes(254)).decode("ascii")
```

时间为 初始化和输出 O(n)，其余操作 O(1)，辅助空间为 O(n)。

## 边界与验证

重复置位或清零不应重复计数，连续两次翻转恢复原状态。输出次序从下标零开始。

本地通过 1 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 数组 · 哈希表 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
