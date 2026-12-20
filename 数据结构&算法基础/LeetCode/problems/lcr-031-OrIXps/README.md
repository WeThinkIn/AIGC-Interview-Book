# LCR 031. LRU 缓存

[力扣中国站原题](https://leetcode.cn/problems/OrIXps/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

维护容量为 c 的键值缓存。命中读取、更新已有键和写入新键都会刷新访问顺序。超过容量时淘汰最久未使用的键。未命中返回 -1。

## 按最近访问顺序维护有序字典

让 OrderedDict 的左端表示最久未用，右端表示最近使用。读取命中和覆盖写入都调用 move_to_end，新增时直接追加到末尾，超出容量后用 popitem(last=False) 删除左端。

容量为 2 时，依次写入 A、B，顺序是 [A, B]。覆盖 A 后应变成 [B, A]。此时写入 C 必须淘汰 B，得到 [A, C]。

## 为什么成立

初始顺序为空。每次只把本次实际访问的键移到右端，其余键的相对顺序不变，因此整张表始终按访问时间从旧到新排列。左端自然是溢出时唯一应该删除的键。未命中不改变顺序。

## Python 3 实现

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

时间为 每次期望 O(1)，辅助空间为 O(c)。

## 边界与验证

普通字典覆盖旧键时不会自动把它挪到末尾。测试以列表维护访问顺序，在 7 种容量下执行共 21,000 次随机读写，并检查每次读出的值。

本地通过 1 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 哈希表 · 链表 · 双向链表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
