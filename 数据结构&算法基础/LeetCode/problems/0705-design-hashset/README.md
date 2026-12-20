# 705. 设计哈希集合

[力扣中国站原题](https://leetcode.cn/problems/design-hashset/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/design-hashset/submissions/764154277/)已核对 29/29 个用例。运行时间 20 ms，击败 **88.67%**，内存 24.4 MB，击败 45.61%。 [查看同语言对比](../../官方判题.md)

在给定非负整数范围内实现集合的加入、删除和存在性查询，不能使用内置哈希表。

## 用一位表示一个有界整数键是否存在

将键除以八得到所在字节，低三位指定字节中的位。加入时按位或置一，删除时与对应位取反的掩码相与，查询时只看该位。

## 为什么成立

每个键都对应唯一的字节和位，同一字节内操作某个位时其余七位不受影响。键域大小 U 为 1,000,001。

## Python 3 实现

```python
class MyHashSet:
    def __init__(self):
        self.bits = bytearray((1_000_000 >> 3) + 1)

    def add(self, key):
        self.bits[key >> 3] |= 1 << (key & 7)

    def remove(self, key):
        self.bits[key >> 3] &= ~(1 << (key & 7))

    def contains(self, key):
        return bool(self.bits[key >> 3] & (1 << (key & 7)))
```

时间为 各操作 O(1)，初始化 O(U/8)，辅助空间为 ⌈U/8⌉ 字节。

## 边界与验证

上界一百万也要留一位，实际需要 125,001 字节。重复加入、删除不存在的键都应保持结果不变。

本地通过 1 组公开输入和 47 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

设计 · 数组 · 哈希表 · 链表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
