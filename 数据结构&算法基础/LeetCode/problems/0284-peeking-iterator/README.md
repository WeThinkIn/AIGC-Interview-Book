# 284. 窥视迭代器

[力扣中国站原题](https://leetcode.cn/problems/peeking-iterator/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0201-0300.md)

[本题判题记录](https://leetcode.cn/problems/peeking-iterator/submissions/764040390/)已核对 15/15 个用例。运行时间 48 ms，击败 **72.15%**，内存 19.4 MB，击败 60.76%。 [查看同语言对比](../../官方判题.md)

为只提供 next 和 hasNext 的迭代器补充 peek 操作，可以预览下个元素而不消耗它。

## 用一个缓存槽保留提前读取的元素

第一次预览时从底层读取并标记缓存有效。后续预览复用缓存。真正读取时若缓存有效就先消费缓存，否则直接读取底层。

## 为什么成立

对外可见的剩余序列始终由缓存里的元素和底层剩余序列拼接而成。预览只是在两部分之间移动分界，序列保持不变。

## Python 3 实现

```python
class PeekingIterator:
    def __init__(self, iterator):
        self.data = iterator
        self.ready = False
        self.preview = None

    def peek(self):
        if not self.ready:
            self.preview = self.data.next()
            self.ready = True
        return self.preview

    def next(self):
        if self.ready:
            self.ready = False
            return self.preview
        return self.data.next()

    def hasNext(self):
        return self.ready or self.data.hasNext()
```

时间为 每次 O(1)，辅助空间为 O(1)。

## 边界与验证

即使底层迭代器已经耗尽，只要缓存有效，hasNext 就必须返回真。

本地通过 1 组公开输入和 64 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

设计 · 数组 · 迭代器

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
