# 2502. 设计内存分配器

[力扣中国站原题](https://leetcode.cn/problems/design-memory-allocator/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

模拟连续内存分配，优先取最靠左的可用块，按编号释放该编号下所有块。

## 字节数组寻找首段空位，按编号记录分配块

用零和一标记空闲与占用，在字节数组里查找指定长度的连续零。每次成功后按编号记录起点和长度，释放时逐块清零并汇总数量。

## 为什么成立

查找返回首个完整匹配的位置，因此满足最靠左的分配要求。所有活跃块互不重叠且登记在唯一编号下，释放时只遍历这一编号的列表就能准确恢复所有对应空位。

## Python 3 实现

```python
from collections import defaultdict


class Allocator:
    def __init__(self, n):
        self.cells = bytearray(n)
        self.blocks = defaultdict(list)

    def allocate(self, size, mID):
        start = self.cells.find(bytes(size))
        if start < 0:
            return -1
        self.cells[start : start + size] = bytes([1]) * size
        self.blocks[mID].append((start, size))
        return start

    def freeMemory(self, mID):
        total = 0
        for start, size in self.blocks.pop(mID, []):
            self.cells[start : start + size] = bytes(size)
            total += size
        return total
```

时间为 分配 O(n + size)，释放 O(实际释放量 + 1)，辅助空间为 O(n + size)。

## 边界与验证

同一编号可以多次申请且位置不连续。失败的分配不登记，不存在的编号释放量为零。

本地通过 1 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 数组 · 哈希表 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
