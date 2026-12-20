# 460. LFU 缓存

[力扣中国站原题](https://leetcode.cn/problems/lfu-cache/) · 困难 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0401-0500.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/lfu-cache/submissions/764147094/)已核对 26/26 个用例。运行时间 132 ms，击败 **87.00%**，内存 77.3 MB，击败 40.46%。 [查看同语言对比](../../官方判题.md)

实现固定容量缓存，优先淘汰访问频次最低者，频次相同则淘汰最久未使用者。

## 分频率维护最久未用顺序

一个字典记录各键的频次和值，另一个字典按频次维护有序桶。访问命中时把键移至下一桶末尾，淘汰时从最低频桶头部取出。

## 为什么成立

同一桶的进入顺序就是这些键最近一次访问的先后次序。若访问后最低桶清空，被移动的键恰好进入下一频次，因此最低频率只需加一。

## Python 3 实现

```python
from collections import OrderedDict


class LFUCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.values = {}
        self.groups = {}
        self.low = 0

    def _touch(self, key, value):
        old, _ = self.values[key]
        bucket = self.groups[old]
        del bucket[key]
        if not bucket:
            del self.groups[old]
            if old == self.low:
                self.low += 1
        self.values[key] = (old + 1, value)
        self.groups.setdefault(old + 1, OrderedDict())[key] = None

    def get(self, key):
        if key not in self.values:
            return -1
        value = self.values[key][1]
        self._touch(key, value)
        return value

    def put(self, key, value):
        if not self.capacity:
            return
        if key in self.values:
            self._touch(key, value)
            return
        if len(self.values) == self.capacity:
            least = self.groups[self.low]
            victim, _ = least.popitem(last=False)
            del self.values[victim]
            if not least:
                del self.groups[self.low]
        self.low = 1
        self.values[key] = (1, value)
        self.groups.setdefault(1, OrderedDict())[key] = None
```

时间为 读写均摊 O(1)，辅助空间为 O(C)，C 为容量。

## 对照实现 · 以可变记录配合按需建立的有序频次桶

按键保存可原地修改的值和频次，按频次维护有序字典。访问时将键移到下一桶末尾，只有目标桶不存在时才创建。

同频次桶内插入顺序正是最近一次访问顺序，最低桶最早插入的键就是应淘汰者。若访问使最低桶变空，新加入的下一桶一定成为最低桶。

时间为 读取和写入均摊 O(1)，辅助空间为 O(C)，C 为容量。更新已有键也算一次使用。移除空桶避免历史频次长期占用空间，容量为零时忽略写入。

```python
from collections import OrderedDict, defaultdict


class LFUCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.keys = {}
        self.lists = defaultdict(OrderedDict)
        self.minimum = 0

    def get(self, key):
        entry = self.keys.get(key)
        if entry is None:
            return -1
        freq = entry[1]
        group = self.lists[freq]
        del group[key]
        if not group:
            del self.lists[freq]
            if freq == self.minimum:
                self.minimum += 1
        entry[1] += 1
        self.lists[freq + 1][key] = None
        return entry[0]

    def put(self, key, value):
        if self.capacity == 0:
            return
        if key in self.keys:
            self.get(key)
            self.keys[key][0] = value
            return
        if len(self.keys) == self.capacity:
            g = self.lists[self.minimum]
            victim, _ = g.popitem(last=False)
            del self.keys[victim]
            if not g:
                del self.lists[self.minimum]
        self.keys[key] = [value, 1]
        self.lists[1][key] = None
        self.minimum = 1
```

## 边界与验证

更新已有键也算一次访问。插入全新键后最低频率重置为一，及时移除空桶控制空间。

本地通过 1 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

设计 · 哈希表 · 链表 · 双向链表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
