# 1847. 最近的房间

[力扣中国站原题](https://leetcode.cn/problems/closest-room/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1801-1900.md)

查询满足最小面积且编号最接近偏好值的房间，等距时取编号较小的房间。

## 按房间号建最大面积线段树，分别寻找左右邻居

把房间按编号排好，用线段树保存每段的最大面积。二分偏好值后，左右分别按离边界由近到远的区间查找，找到可行段时优先下探靠近偏好值的一侧。

## 为什么成立

最大面积低于门槛的整段都能排除。左右搜索分别找到不小于偏好值的最小合格编号和小于偏好值的最大合格编号，其余房间不会更近。

## Python 3 实现

```python
from bisect import bisect_left


class Solution:
    def closestRoom(self, rooms, queries):
        a = sorted(rooms)
        ids = [p for p, _ in a]
        n = len(ids)
        size = 1 << (n - 1).bit_length()
        tree = [0] * (size * 2)
        for i, (_, v) in enumerate(a):
            tree[size + i] = v
        for i in range(size - 1, 0, -1):
            tree[i] = max(tree[i * 2], tree[i * 2 + 1])

        def search(i, need, step):
            j = size + i
            limit = 2 * size if step == 1 else size - 1
            while j and j != limit:
                if j == 1 or j % 2 == (step == 1):
                    if tree[j] >= need:
                        while j < size:
                            j = 2 * j + (step == -1)
                            if tree[j] < need:
                                j += step
                        return ids[j - size]
                    j += step
                j //= 2
                limit //= 2
            return None

        out = []
        for target, need in queries:
            i = bisect_left(ids, target)
            left = search(i - 1, need, -1) if i else None
            right = search(i, need, 1) if i < n else None
            if left is None:
                out.append(right if right is not None else -1)
            elif right is None or target - left <= right - target:
                out.append(left)
            else:
                out.append(right)
        return out
```

时间为 O((n+q) log(n+1))，辅助空间为 O(n)，不计结果。

## 边界与验证

树的补齐位置面积为零，正面积门槛可自然排除它们。两侧都无解返回负一。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 二分查找 · 有序集合 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
