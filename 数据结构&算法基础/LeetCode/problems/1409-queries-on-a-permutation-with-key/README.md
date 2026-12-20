# 1409. 查询带键的排列

[力扣中国站原题](https://leetcode.cn/problems/queries-on-a-permutation-with-key/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1401-1500.md)

依次查询一个排列中指定数字的下标，再将该数字移到队首。

## 预留队首位置并用树状数组求当前排名

在初始排列前预留 q 个位置。树状数组中占用的位置记一，查询时统计旧位置之前已占用的位置数，再把这一项搬到新的最前空位。

## 为什么成立

物理位置递增对应当前排列次序。搬到更前的空位后其他元素的相对次序不变，前面有多少个占用位置就是其零基下标。

## Python 3 实现

```python
class Solution:
    def processQueries(self, queries, m):
        q = len(queries)
        size = q + m
        tree = [0] * (size + 1)
        place = [q + i for i in range(m + 1)]

        def add(i, change):
            while i <= size:
                tree[i] += change
                i += i & -i

        for i in range(q + 1, size + 1):
            tree[i] = (i & -i) if i - (i & -i) >= q else i - q
        out = []
        for front, x in zip(range(q, 0, -1), queries):
            i = place[x] - 1
            count = 0
            while i:
                count += tree[i]
                i -= i & -i
            out.append(count)
            add(place[x], -1)
            place[x] = front
            add(front, 1)
        return out
```

时间为 O(m+q log(m+q))，辅助空间为 O(m+q)。

## 边界与验证

同一个数字可以反复查询，每次都要更新它的当前位置。初始树状数组可按每段与占用区间的交集长度直接填充。

本地通过 3 组公开输入和 82 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树状数组 · 数组 · 模拟 · Sqrt Decomposition

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
