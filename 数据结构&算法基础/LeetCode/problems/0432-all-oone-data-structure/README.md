# 432. 全 O(1) 的数据结构

[力扣中国站原题](https://leetcode.cn/problems/all-oone-data-structure/) · 困难 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0401-0500.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/all-oone-data-structure/submissions/764160183/)已核对 25/25 个用例。运行时间 71 ms，击败 **72.17%**，内存 36.7 MB，击败 16.50%。 [查看同语言对比](../../官方判题.md)

设计支持字符串计数增减、查询最大计数键和最小计数键的结构。

## 用相邻计数桶维护有序双向链表

按计数升序把非空桶连成双向链表，用哈希表记录每个键所在的桶。计数每次只变一，因此只需检查相邻桶，必要时在相邻位置新建。

## 为什么成立

若相邻桶的计数与目标不同，两者之间没有其他现存整数计数可阻挡插入。移走空桶后，哨兵的首尾邻居始终对应最小和最大计数。

## Python 3 实现

```python
from collections import OrderedDict


class Bucket:
    def __init__(self, count):
        self.count = count
        self.keys = OrderedDict()
        self.prev = self.next = self


class AllOne:
    def __init__(self):
        self.root = Bucket(0)
        self.where = {}

    def _after(self, left, count):
        node = Bucket(count)
        node.prev, node.next = left, left.next
        left.next.prev = left.next = node
        return node

    def _move(self, key, old, new):
        if new is not None:
            self.where[key] = new
            new.keys[key] = None
        else:
            del self.where[key]
        if old is not self.root:
            del old.keys[key]
            if not old.keys:
                old.prev.next = old.next
                old.next.prev = old.prev

    def inc(self, key):
        cur = self.where.get(key, self.root)
        nxt = cur.next
        if nxt.count != cur.count + 1:
            nxt = self._after(cur, cur.count + 1)
        self._move(key, cur, nxt)

    def dec(self, key):
        cur = self.where[key]
        prev = cur.prev
        if cur.count == 1:
            prev = None
        elif prev.count != cur.count - 1:
            prev = self._after(prev, cur.count - 1)
        self._move(key, cur, prev)

    def getMaxKey(self):
        return next(iter(self.root.prev.keys), "")

    def getMinKey(self):
        return next(iter(self.root.next.keys), "")
```

时间为 各操作期望 O(1)，辅助空间为 O(n)，n 为当前键数。

## 对照实现 · 频次桶内用紧凑数组和尾项回填

有序双向链表只保存非空频次桶，每个桶用列表存键。位置表同时记录桶及桶内下标，移出时把列表尾项放进空位。

增减一次只会移动到相邻频次，缺桶时直接插入。回填只改变一个键的下标，更新位置表后仍可直接定位。非空首尾桶始终对应最小与最大频次。

时间为 每次操作均摊期望 O(1)，辅助空间为 O(u)，u 为不同键数。减到零要删键，空桶也应立刻摘掉。并列时取桶尾即可。

```python
class Group:
    __slots__ = ("freq", "keys", "prev", "next")

    def __init__(self, freq):
        self.freq = freq
        self.keys = []
        self.prev = self.next = self


class AllOne:
    def __init__(self):
        self.head = Group(0)
        self.pos = {}

    def _change(self, key, delta):
        old, i = self.pos.get(key, (self.head, 0))
        target = old.freq + delta
        if target:
            left = old if delta > 0 else old.prev
            dest = old.next if delta > 0 else left
            if dest.freq != target:
                dest = Group(target)
                dest.prev = left
                dest.next = left.next
                left.next.prev = dest
                left.next = dest
            self.pos[key] = (dest, len(dest.keys))
            dest.keys.append(key)
        else:
            del self.pos[key]
        if old is self.head:
            return
        last = old.keys.pop()
        if i < len(old.keys):
            old.keys[i] = last
            self.pos[last] = (old, i)
        if not old.keys:
            old.prev.next = old.next
            old.next.prev = old.prev

    def inc(self, key):
        self._change(key, 1)

    def dec(self, key):
        self._change(key, -1)

    def getMaxKey(self):
        return self.head.prev.keys[-1] if self.pos else ""

    def getMinKey(self):
        return self.head.next.keys[-1] if self.pos else ""
```

## 边界与验证

计数从一减到零时彻底移除键。桶内用有序字典直接读取首个键，空结构查询返回空串。

本地通过 1 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

设计 · 哈希表 · 链表 · 双向链表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
