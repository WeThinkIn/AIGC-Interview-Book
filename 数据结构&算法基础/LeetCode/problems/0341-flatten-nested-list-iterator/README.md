# 341. 扁平化嵌套列表迭代器

[力扣中国站原题](https://leetcode.cn/problems/flatten-nested-list-iterator/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0301-0400.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/flatten-nested-list-iterator/submissions/764146235/)已核对 43/43 个用例。运行时间 64 ms，击败 **76.99%**，内存 21.6 MB，击败 61.06%。 [查看同语言对比](../../官方判题.md)

逐项读取任意嵌套列表中的整数，要求顺序与从左到右完全展开后相同。

## 用嵌套迭代器栈按需取得下一个整数

每层只保存一个可继续读取的迭代器。遇到子列表就压入新迭代器，耗尽一层就弹出，遇到整数则缓存并等待 next 读取。

## 为什么成立

栈顶表示当前深度优先遍历的最内层，返回外层时会从刚才的子列表之后继续。缓存让任意多次 hasNext 都不会消耗下一个整数。n 包含子列表和整数，h 为嵌套深度。

## Python 3 实现

```python
class NestedIterator:
    def __init__(self, nestedList):
        self.stack = [iter(nestedList)]
        self.buffer = None

    def next(self):
        if self.buffer is None:
            self.hasNext()
        value = self.buffer
        self.buffer = None
        return value

    def hasNext(self):
        if self.buffer is not None:
            return True
        while self.stack:
            item = next(self.stack[-1], None)
            if item is None:
                self.stack.pop()
            elif item.isInteger():
                self.buffer = item.getInteger()
                return True
            else:
                self.stack.append(iter(item.getList()))
        return False
```

时间为 遍历全部 O(n)，辅助空间为 O(h)。

## 对照实现 · 构造时用栈展开全部整数

把子列表逆序压栈，遇到整数就写进结果数组。构造完成后用下标记录下一项，查询时只比较下标与数组长度。

栈顶始终是深度优先从左到右尚未访问的第一项。展开列表时让它的第一个子项先出栈，因此写入顺序与题目要求一致。

时间为 构造 O(N)，每次查询 O(1)，辅助空间为 O(N)。整份数据只需读取一小段时，主版可以少做展开。这里以预处理和额外存储换取稳定的常数时间查询，空列表不会产生占位。

```python
class NestedIterator:
    def __init__(self, nestedList):
        pending = list(reversed(nestedList))
        flat = []
        while pending:
            item = pending.pop()
            if item.isInteger():
                flat.append(item.getInteger())
            else:
                pending.extend(reversed(item.getList()))
        self.values = flat
        self.i = 0

    def next(self):
        i = self.i
        self.i = i + 1
        return self.values[i]

    def hasNext(self):
        return self.i < len(self.values)
```

## 边界与验证

空列表要跳过。零也是有效整数，缓存判空应明确检查 None。

本地通过 2 组公开输入和 65 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

栈 · 树 · 深度优先搜索 · 设计

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
