# 146. LRU 缓存

[力扣中国站原题](https://leetcode.cn/problems/lru-cache/) · 中等 · 链表 · [主实现](solution.py) · [对照实现](alternative.py) · [同类题](../../Hot100.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/lru-cache/submissions/764026631/)已核对 23/23 个用例。运行时间 18 ms，击败 **85.36%**，内存 28.9 MB，击败 42.42%。 [查看同语言对比](../../官方判题.md)

维护容量为 `c` 的键值缓存。命中读取、更新已有键和写入新键都会刷新访问顺序。超过容量时淘汰最久未使用的键。未命中返回 `-1`。

## 按最近访问顺序维护有序字典

让 `OrderedDict` 的左端表示最久未用，右端表示最近使用。读取命中和覆盖写入都调用 `move_to_end`，新增时直接追加到末尾，超出容量后用 `popitem(last=False)` 删除左端。

容量为 2 时，依次写入 A、B，顺序是 `[A, B]`。覆盖 A 后应变成 `[B, A]`。此时写入 C 必须淘汰 B，得到 `[A, C]`。

## 为什么成立

初始顺序为空。每次只把本次实际访问的键移到右端，其余键的相对顺序不变，因此整张表始终按访问时间从旧到新排列。左端自然是溢出时唯一应该删除的键。未命中不改变顺序。

## Python 3 实现

设计题直接提交 `LRUCache` 类。

```python
from collections import OrderedDict


class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.values = OrderedDict()

    def get(self, key: int) -> int:
        if key not in self.values:
            return -1
        self.values.move_to_end(key)
        return self.values[key]

    def put(self, key: int, value: int) -> None:
        if key in self.values:
            self.values.move_to_end(key)
        self.values[key] = value
        if len(self.values) > self.capacity:
            self.values.popitem(last=False)
```

时间复杂度为 `每次期望 O(1)`，辅助空间为 `O(c)`。

哈希表定位键，有序结构维护前后关系。按哈希查找的平均代价和表扩容的摊销代价计算，读写为常数级。若面试要求手写底层结构，用字典保存节点引用，再用双向链表完成摘除和尾插。

可对照[另一种写法](alternative.py)，用哈希表与带头尾哨兵的双向链表实现同样的读写操作。满员时复用最旧节点，在改键之前从哈希表删除旧映射。 该版本的[官方记录](https://leetcode.cn/problems/lru-cache/submissions/764026631/)显示运行时间击败 85.36%，内存击败 42.42%。

## 对照实现 · 手写双向链表并复用淘汰节点

字典定位节点，双向链表按新旧排列。命中时摘下并接到尾部，容量满时取最旧节点，先删除它在字典中的旧键，再写入新键和值。平均每次读写 O(1)，容量为 c 时占用 O(c) 空间。

```python
class _Entry:
    __slots__ = ("key", "value", "previous", "following")

    def __init__(self, key, value):
        self.key = key
        self.value = value
        self.previous = None
        self.following = None


class LRUCache:
    def __init__(self, capacity: int):
        self.capacity = capacity
        self.by_key = {}
        self.first, self.last = _Entry(None, None), _Entry(None, None)
        self.first.following = self.last
        self.last.previous = self.first

    def _remove(self, node):
        node.previous.following = node.following
        node.following.previous = node.previous

    def _append(self, node):
        node.previous = self.last.previous
        node.following = self.last
        self.last.previous.following = node
        self.last.previous = node

    def get(self, key: int) -> int:
        node = self.by_key.get(key)
        if node is None:
            return -1
        self._remove(node)
        self._append(node)
        return node.value

    def put(self, key: int, value: int) -> None:
        node = self.by_key.get(key)
        if node is None:
            if len(self.by_key) == self.capacity:
                # 复用被淘汰的节点，减少缓存反复满载时的小对象分配。
                node = self.first.following
                self._remove(node)
                del self.by_key[node.key]
                node.key = key
                node.value = value
            else:
                node = _Entry(key, value)
            self.by_key[key] = node
        else:
            self._remove(node)
            node.value = value
        self._append(node)
```

## 边界与验证

普通字典覆盖旧键时不会自动把它挪到末尾。测试以列表维护访问顺序，在 7 种容量下执行共 21,000 次随机读写，并检查每次读出的值。

主实现已通过本地测试。力扣中国站官方通过。 [提交 764025988](https://leetcode.cn/problems/lru-cache/submissions/764025988/) 的运行时间击败 84.10%，内存击败 41.84%。 [查看验证记录](verification.json)

[回到题解目录](../../README.md) · [两种实现的本地对比](../../本地对比.md) · [复习相关原理](../../../02_线性数据结构高频考点.md#q-008)
