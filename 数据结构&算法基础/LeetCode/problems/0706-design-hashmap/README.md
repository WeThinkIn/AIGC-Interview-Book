# 706. 设计哈希映射

[力扣中国站原题](https://leetcode.cn/problems/design-hashmap/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/design-hashmap/submissions/764154343/)已核对 40/40 个用例。运行时间 22 ms，击败 **97.49%**，内存 23 MB，击败 40.59%。 [查看同语言对比](../../官方判题.md)

不用内置哈希表实现整数键值的新增、覆盖、读取和删除。

## 按需分配的分页直接寻址

将键的低八位作为页内位置，其余位作为页号。第一次在某页写入时才建立这一页，用负一表示尚无对应值。

## 为什么成立

每个合法键都能唯一分解为页号乘 256 加页内位置，不会有两个键共用同一单元。固定页大小使首次分配一页的耗时也有常数上界。

## Python 3 实现

```python
class MyHashMap:
    def __init__(self):
        self.pages = [None] * ((1000000 >> 8) + 1)

    def put(self, key, value):
        i = key >> 8
        if self.pages[i] is None:
            self.pages[i] = [-1] * 256
        self.pages[i][key & 255] = value

    def get(self, key):
        row = self.pages[key >> 8]
        return -1 if row is None else row[key & 255]

    def remove(self, key):
        row = self.pages[key >> 8]
        if row is not None:
            row[key & 255] = -1
```

时间为 初始化 O(⌈U/256⌉)，每次读写 O(1)，U 为键域大小，辅助空间为 O(⌈U/256⌉+256p)，p 为分配的页数。

## 边界与验证

键和值都可以是零，负一才是合法的缺失标记。删除从未建立的页不用分配内存。

本地通过 1 组公开输入和 45 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

设计 · 数组 · 哈希表 · 链表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
