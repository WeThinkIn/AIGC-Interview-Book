# 382. 链表随机节点

[力扣中国站原题](https://leetcode.cn/problems/linked-list-random-node/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/linked-list-random-node/submissions/764046724/)已核对 8/8 个用例。运行时间 3 ms，击败 **98.31%**，内存 22.6 MB，击败 91.57%。 [查看同语言对比](../../官方判题.md)

从只读链表中等概率选取一个节点并返回其值，可能需要抽取很多次。

## 用一次遍历换取常数时间抽样

在构造函数中按链表顺序保存所有节点的值。抽样时直接在数组中随机选择一个位置。

## 为什么成立

节点与数组位置一一对应。随机下标均匀分布，重复值仍占据各自的位置，因此每个节点的机会相同。

## Python 3 实现

```python
from random import choice


class Solution:
    def __init__(self, head):
        self.values = []
        while head:
            self.values.append(head.val)
            head = head.next

    def getRandom(self):
        return choice(self.values)
```

时间为 构造 O(n)，抽样 O(1)，辅助空间为 O(n)。

## 边界与验证

若链表过大无法保存，可改用蓄水池抽样。遍历到第 i 个节点时以 1/i 的概率换成该值，代价是每次抽样都要遍历链表。

本地通过 1 组公开输入和 46 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

水塘抽样 · 链表 · 数学 · 随机化

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
