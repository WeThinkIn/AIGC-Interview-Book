# 381. O(1) 时间插入、删除和获取随机元素 - 允许重复

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/381/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 用字典同时保存位置和插入顺序

每个值对应一本下标字典，通过 popitem 取出一个真实出现位置。用数组末尾的元素填补空洞，再把那个元素的位置从旧尾标改成空洞下标。被移走的值和尾元素相同时，两步都作用在同一个字典中。抽样仍按数组下标等概率进行。操作均摊期望 O(1)，存储 O(n)。

该 Python 3 版本已通过 1 组公开样例和 46 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
from random import choice


class RandomizedCollection:
    def __init__(self):
        self.data = []
        self.index = {}

    def insert(self, val):
        slots = self.index.get(val)
        fresh = slots is None
        if fresh:
            slots = self.index[val] = {}
        slots[len(self.data)] = None
        self.data.append(val)
        return fresh

    def remove(self, val):
        positions = self.index.get(val)
        if positions is None:
            return False
        i, _ = positions.popitem()
        x = self.data.pop()
        if i != len(self.data):
            self.data[i] = x
            tail = self.index[x]
            del tail[len(self.data)]
            tail[i] = None
        if not positions:
            del self.index[val]
        return True

    def getRandom(self):
        return choice(self.data)
```
