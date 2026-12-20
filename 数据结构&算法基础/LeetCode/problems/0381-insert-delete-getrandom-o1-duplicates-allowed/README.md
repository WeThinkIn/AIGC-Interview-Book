# 381. O(1) 时间插入、删除和获取随机元素 - 允许重复

[力扣中国站原题](https://leetcode.cn/problems/insert-delete-getrandom-o1-duplicates-allowed/) · 困难 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0301-0400.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/insert-delete-getrandom-o1-duplicates-allowed/submissions/764146684/)已核对 33/33 个用例。运行时间 228 ms，击败 **26.03%**，内存 88.3 MB，击败 24.66%。 [查看同语言对比](../../官方判题.md)

实现允许重复值的集合，支持增加、删除一次出现和等概率抽取一个存储位置。

## 为每个值保存全部下标，删除时用尾元素补位

每个出现都占用数组中的一个槽位。一个值可能出现多次，用集合记录它的所有下标。删除时弹出一个下标，把数组末项移到这里，并同步更新对应集合。

## 为什么成立

数组始终紧凑，位置集合恰好列出每个值的全部出现。均匀选择下标时，某值被抽中的概率自然与其出现次数成正比。

## Python 3 实现

```python
from random import choice


class RandomizedCollection:
    def __init__(self):
        self.data = []
        self.where = {}

    def insert(self, val):
        positions = self.where.setdefault(val, set())
        positions.add(len(self.data))
        self.data.append(val)
        return len(positions) == 1

    def remove(self, val):
        if val not in self.where:
            return False
        slots = self.where[val]
        pos = slots.pop()
        last = self.data.pop()
        if pos < len(self.data):
            dest = self.where[last]
            dest.remove(len(self.data))
            dest.add(pos)
            self.data[pos] = last
        if not slots:
            del self.where[val]
        return True

    def getRandom(self):
        return choice(self.data)
```

时间为 各操作期望摊还 O(1)，辅助空间为 O(n)。

## 对照实现 · 双向下标维护重复值的位置

按值分组记录其在主数组中的位置。主数组每项额外保存它在分组列表里的下标。删除时用末项填坑，通过下标直接修正末项对应的位置。

主数组每个位置恰好对应一个分组槽位，交换后只需修正被移动项的槽位。随机选择主数组位置使每个副本的抽中概率相同。

时间为 插入、删除均摊期望 O(1)，采样 O(1) 期望，辅助空间为 O(n)。移出的值与末项相同时，两者可以是不同副本。应先从分组尾部删除指定副本，再更新移动项。

```python
from random import choice


class RandomizedCollection:
    def __init__(self):
        self.values = []
        self.offset = []
        self.positions = {}

    def insert(self, val):
        pos = self.positions.setdefault(val, [])
        self.offset.append(len(pos))
        pos.append(len(self.values))
        self.values.append(val)
        return len(pos) == 1

    def remove(self, val):
        pos = self.positions.get(val)
        if not pos:
            return False
        i = pos.pop()
        v, j = self.values.pop(), self.offset.pop()
        if i < len(self.values):
            self.values[i], self.offset[i] = v, j
            self.positions[v][j] = i
        if not pos:
            del self.positions[val]
        return True

    def getRandom(self):
        return choice(self.values)
```

## 边界与验证

若尾项与被删除的值相等，两个下标集合是同一个对象。先修正尾项的位置，再决定是否删去整个集合。

本地通过 1 组公开输入和 46 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

设计 · 数组 · 哈希表 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
