# 352. 将数据流变为多个不相交区间

[力扣中国站原题](https://leetcode.cn/problems/data-stream-as-disjoint-intervals/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/data-stream-as-disjoint-intervals/submissions/764045622/)已核对 9/9 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.2 MB，击败 81.54%。 [查看同语言对比](../../官方判题.md)

在整数流中不断添加新数字，并随时返回由已有数字组成的所有最大连续区间。

## 只合并新数字左右相邻的连续分量

每个不同数字对应一个并查集节点。新值只与相差一的已有数字合并，根节点维护当前区间的左右边界。输出时对所有根的区间按左端点排序。

## 为什么成立

整数连续区间与相邻整数连边后的连通分量完全一致。插入只会新建一个点或连接它左右的分量。按区间大小合并并配合路径压缩实现高效更新。k 为区间数。

## Python 3 实现

```python
class SummaryRanges:
    def __init__(self):
        self.parent = {}
        self.ends = {}

    def find(self, x):
        p = self.parent
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def addNum(self, value):
        if value in self.parent:
            return
        self.parent[value] = value
        self.ends[value] = [value, value]
        for x in (value - 1, value + 1):
            if x not in self.parent:
                continue
            a, b = self.find(value), self.find(x)
            if a == b:
                continue
            if self.ends[a][1] - self.ends[a][0] < self.ends[b][1] - self.ends[b][0]:
                a, b = b, a
            self.parent[b] = a
            lo, hi = self.ends.pop(b)
            self.ends[a] = [min(lo, self.ends[a][0]), max(hi, self.ends[a][1])]

    def getIntervals(self):
        return [row.copy() for row in sorted(self.ends.values())]
```

时间为 加入摊还 O(α(n))，查询 O(k log(k+1))，辅助空间为 O(n)。

## 边界与验证

重复插入应直接忽略。返回区间副本，避免调用者改动内部记录。

本地通过 1 组公开输入和 64 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

并查集 · 设计 · 哈希表 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
