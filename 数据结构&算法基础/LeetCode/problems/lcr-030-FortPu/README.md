# LCR 030. O(1) 时间插入、删除和获取随机元素

[力扣中国站原题](https://leetcode.cn/problems/FortPu/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

支持插入、删除并等概率获取一个当前存在的不同元素。

## 紧凑数组配合值到下标的哈希表

数组连续存放所有元素，哈希表保存对应下标。删除中间位置时弹出末尾元素填入空位，随后更新该元素的下标。

## 为什么成立

每次操作后，数组仍与集合中的元素一一对应且没有空洞。在所有有效下标中均匀取一个，等价于在所有元素中均匀取一个。

## Python 3 实现

```python
from random import choice


class RandomizedSet:
    def __init__(self):
        self.values = []
        self.index = {}

    def insert(self, val):
        if val in self.index:
            return False
        self.index[val] = len(self.values)
        self.values.append(val)
        return True

    def remove(self, val):
        if val not in self.index:
            return False
        i = self.index.pop(val)
        last = self.values.pop()
        if i < len(self.values):
            self.values[i] = last
            self.index[last] = i
        return True

    def getRandom(self):
        return choice(self.values)
```

时间为 每次期望 O(1)，辅助空间为 O(n)。

## 边界与验证

删除的正好是尾元素时没有位置需要回填，不能再向哈希表写回已经删除的元素。

本地通过 1 组公开输入和 90 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 数组 · 哈希表 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
