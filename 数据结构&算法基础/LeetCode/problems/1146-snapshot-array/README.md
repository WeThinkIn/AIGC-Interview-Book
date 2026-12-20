# 1146. 快照数组

[力扣中国站原题](https://leetcode.cn/problems/snapshot-array/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

设计支持单点写入、生成快照和按快照编号读取旧值的数组。

## 按下标压缩版本历史并二分读取

每个下标单独按版本追加记录。同一版本内的多次写入只保留最后一次，快照只递增编号，读取时二分寻找最后一个不晚于目标版本的更新。

## 为什么成立

一个位置在两次写入之间的快照值不变。版本递增且同一版本只保留生效值，查到的最后一次写入恰好就是所求。

## Python 3 实现

```python
from bisect import bisect_right


class SnapshotArray:
    def __init__(self, length):
        self.history = [[] for _ in range(length)]
        self.version = 0

    def set(self, index, val):
        h = self.history[index]
        if h and h[-1][0] == self.version:
            h[-1] = (self.version, val)
        else:
            h.append((self.version, val))

    def snap(self):
        self.version += 1
        return self.version - 1

    def get(self, index, snap_id):
        h = self.history[index]
        i = bisect_right(h, snap_id, key=lambda p: p[0])
        return h[i - 1][1] if i else 0
```

时间为 初始化 O(n)，写入与快照均摊 O(1)，读取 O(log(m+1))，辅助空间为 O(n+u)。

## 边界与验证

首次写入以前返回零。m 是该位置的历史记录数，u 是所有位置合并同版写入后的总记录数。

本地通过 1 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 数组 · 哈希表 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
