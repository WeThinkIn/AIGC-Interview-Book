# 380. O(1) 时间插入、删除和获取随机元素

[力扣中国站原题](https://leetcode.cn/problems/insert-delete-getrandom-o1/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0301-0400.md)

本次实测优先选用[主实现](solution.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/insert-delete-getrandom-o1/submissions/764046574/)已核对 21/21 个用例。运行时间 111 ms，击败 **67.27%**，内存 55.7 MB，击败 78.51%。 [查看同语言对比](../../官方判题.md)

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

## 对照实现 · 一次哈希操作定位插入和删除位置

用 setdefault 登记新值的尾下标，用带默认值的 pop 同时查找和移除旧下标，删除中间值时用数组末项填空。

所有已有元素的下标均严格小于当前长度，返回当前长度就表示刚插入。删后仍保持无空隙的数组，均匀抽取下标即可等概率抽取元素。

时间为 各操作均摊期望 O(1)，辅助空间为 O(n)。删除下标为零的元素时不能把它当成不存在。删除末元素时跳过回填。

```python
from random import choice


class RandomizedSet:
    def __init__(self):
        self.data = []
        self.pos = {}

    def insert(self, val):
        i = self.pos.setdefault(val, len(self.data))
        if i < len(self.data):
            return False
        self.data.append(val)
        return True

    def remove(self, val):
        i = self.pos.pop(val, None)
        if i is None:
            return False
        last = self.data.pop()
        if val != last:
            self.pos[last] = i
            self.data[i] = last
        return True

    def getRandom(self):
        return choice(self.data)
```

## 边界与验证

删除的正好是尾元素时没有位置需要回填，不能再向哈希表写回已经删除的元素。

本地通过 1 组公开输入和 90 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

设计 · 数组 · 哈希表 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
