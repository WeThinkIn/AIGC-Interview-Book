# 641. 设计循环双端队列

[力扣中国站原题](https://leetcode.cn/problems/design-circular-deque/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/design-circular-deque/submissions/764150668/)已核对 54/54 个用例。运行时间 6 ms，击败 **70.72%**，内存 19.6 MB，击败 100.00%。 [查看同语言对比](../../官方判题.md)

构造容量固定的双端队列。

## 用环形下标处理双端插入和删除

用数组、队首下标和有效长度表示队列。首端操作改变起始下标，尾端操作由起始下标和长度确定目标位置。

## 为什么成立

连续的逻辑位置经过取模后对应环形数组中相邻的物理单元。首端插入向前扩展一格，尾端插入向后扩展一格，删除则反向收缩。

## Python 3 实现

```python
class MyCircularDeque:
    def __init__(self, k):
        self.data = [0] * k
        self.i = self.size = 0

    def insertFront(self, value):
        if self.isFull():
            return False
        self.i = (self.i - 1) % len(self.data)
        self.data[self.i] = value
        self.size += 1
        return True

    def insertLast(self, value):
        if self.isFull():
            return False
        self.data[(self.i + self.size) % len(self.data)] = value
        self.size += 1
        return True

    def deleteFront(self):
        if not self.size:
            return False
        self.i = (self.i + 1) % len(self.data)
        self.size -= 1
        return True

    def deleteLast(self):
        if not self.size:
            return False
        self.size -= 1
        return True

    def getFront(self):
        return self.data[self.i] if self.size else -1

    def getRear(self):
        return self.data[(self.i + self.size - 1) % len(self.data)] if self.size else -1

    def isEmpty(self):
        return self.size == 0

    def isFull(self):
        return self.size == len(self.data)
```

时间为 初始化 O(k)，每个操作 O(1)，辅助空间为 O(k)。

## 边界与验证

容量为一时首尾可能在同一格，判空和判满都依赖长度。操作失败不得改变已有元素。

本地通过 1 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

设计 · 队列 · 数组 · 链表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
