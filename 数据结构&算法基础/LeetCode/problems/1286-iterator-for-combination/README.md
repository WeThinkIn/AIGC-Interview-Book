# 1286. 字母组合迭代器

[力扣中国站原题](https://leetcode.cn/problems/iterator-for-combination/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

给定已经排序且不重复的字符，按字典序逐个生成指定长度的组合。

## 维护当前组合的严格递增下标

初始使用最小的 k 个下标。输出后从末尾找还能增大的最右位置，加一后把后面的下标依次紧挨排好。

## 为什么成立

让变化位置尽量靠右可保留最长前缀，再将其余位置恢复到允许的最小值，就得到严格大于当前组合的最小后继。

## Python 3 实现

```python
class CombinationIterator:
    def __init__(self, characters, combinationLength):
        self.s = characters
        self.pos = list(range(combinationLength))
        self.valid = True

    def next(self):
        a = self.pos
        out = "".join(self.s[i] for i in a)
        offset = len(self.s) - len(a)
        i = len(a) - 1
        while i >= 0 and a[i] == offset + i:
            i -= 1
        if i < 0:
            self.valid = False
        else:
            a[i] += 1
            for j in range(i + 1, len(a)):
                a[j] = a[j - 1] + 1
        return out

    def hasNext(self):
        return self.valid
```

时间为 初始化与 next 为 O(k)，hasNext 为 O(1)，辅助空间为 O(k)。

## 边界与验证

所有下标都达到各自上限后标记耗尽。反复询问 hasNext 不会提前消耗结果。

本地通过 1 组公开输入和 68 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

设计 · 字符串 · 回溯 · 迭代器

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
