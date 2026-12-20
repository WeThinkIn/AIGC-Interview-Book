# 307. 区域和检索 - 数组可修改

[力扣中国站原题](https://leetcode.cn/problems/range-sum-query-mutable/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0301-0400.md)

[本题判题记录](https://leetcode.cn/problems/range-sum-query-mutable/submissions/764044054/)已核对 16/16 个用例。运行时间 294 ms，击败 **90.67%**，内存 37.5 MB，击败 73.60%。 [查看同语言对比](../../官方判题.md)

数组允许单点赋值，并要快速查询任意闭区间的元素和。

## 线性构造树状数组

树状数组的一基位置 i 存储以 i 结尾、长度为最低置位值的区间和。建表时从小到大把已完成的区间传给父节点。修改时沿父节点累加新旧差值。

## 为什么成立

查询前缀时每次消去最低置位，就能按互不重叠的区间覆盖整个前缀。单点修改沿相反方向只经过包含该点的区间，因此所有区间和始终正确。

## Python 3 实现

```python
class NumArray:
    def __init__(self, nums):
        self.a = nums[:]
        self.bit = [0] + nums[:]
        for i in range(1, len(self.bit)):
            j = i + (i & -i)
            if j < len(self.bit):
                self.bit[j] += self.bit[i]

    def update(self, index, val):
        diff = val - self.a[index]
        self.a[index] = val
        i = index + 1
        while i < len(self.bit):
            self.bit[i] += diff
            i += i & -i

    def _sum(self, i):
        total = 0
        while i:
            total += self.bit[i]
            i -= i & -i
        return total

    def sumRange(self, left, right):
        return self._sum(right + 1) - self._sum(left)
```

时间为 初始化 O(n)，修改和查询 O(log n)，辅助空间为 O(n)。

## 边界与验证

外部下标从零开始，内部从一开始。赋值操作要换算成差值，不能把新值直接加到树上。

本地通过 1 组公开输入和 75 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

设计 · 树状数组 · 线段树 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
