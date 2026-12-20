# 900. RLE 迭代器

[力扣中国站原题](https://leetcode.cn/problems/rle-iterator/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0801-0900.md)

每次从游程编码序列消费 n 项，返回本次最后消费的值，数量不足则返回负一。

## 只保存当前段下标与剩余次数

保存当前段的频数下标和未消费数量。如果当前段能满足请求，就减少剩余数量并返回该段值；否则扣去整段后进入下一段。

## 为什么成立

指针始终指向第一个尚未完全跳过的段。每段最多向后移动一次，即使单段代表十亿个元素也只做一次整数运算。

## Python 3 实现

```python
class RLEIterator:
    def __init__(self, encoding):
        self.data = encoding
        self.i = 0
        self.left = encoding[0]

    def next(self, n):
        while self.i < len(self.data):
            if n <= self.left:
                self.left -= n
                return self.data[self.i + 1]
            n -= self.left
            self.i += 2
            if self.i < len(self.data):
                self.left = self.data[self.i]
        return -1
```

时间为 初始化 O(1)，共 Q 次查询 O(Q+m)，m 为编码长度，辅助空间为 O(1)，保留输入引用。

## 边界与验证

恰好耗完一段时要返回本段值。零长度段在循环中自动跳过，耗尽后重复调用仍返回负一。

本地通过 1 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 数组 · 计数 · 迭代器

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
