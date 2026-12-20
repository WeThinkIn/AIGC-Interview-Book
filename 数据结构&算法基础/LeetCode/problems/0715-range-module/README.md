# 715. Range 模块

[力扣中国站原题](https://leetcode.cn/problems/range-module/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0701-0800.md)

[本题判题记录](https://leetcode.cn/problems/range-module/submissions/764154771/)已核对 56/56 个用例。运行时间 62 ms，击败 **85.00%**，内存 24 MB，击败 65.00%。 [查看同语言对比](../../官方判题.md)

动态维护半开区间集合，支持加入、移除和查询一整段是否被覆盖。

## 用有序端点的奇偶性表示覆盖状态

把互不相邻的区间摊平成左右端点交替的有序列表。二分找出受影响的全部端点，在覆盖状态需要变化的两侧补上边界。

## 为什么成立

从最左侧未覆盖处开始，每经过一个端点覆盖状态翻转一次。加入时内部统一为覆盖，只在外侧原本未覆盖处建立边界；删除时正好相反。查询左端处必须已覆盖，且到右端之前不能再跨过端点。

## Python 3 实现

```python
from bisect import bisect_left, bisect_right


class RangeModule:
    def __init__(self):
        self.ends = []

    def addRange(self, left, right):
        a = self.ends
        i, j = bisect_left(a, left), bisect_right(a, right)
        a[i:j] = ([] if i & 1 else [left]) + ([] if j & 1 else [right])

    def queryRange(self, left, right):
        a = self.ends
        i = bisect_right(a, left)
        return bool(i & 1) and i == bisect_left(a, right)

    def removeRange(self, left, right):
        a = self.ends
        i, j = bisect_left(a, left), bisect_right(a, right)
        a[i:j] = ([left] if i & 1 else []) + ([right] if j & 1 else [])
```

时间为 查询 O(log m)，更新 O(m)，m 为端点数，辅助空间为 O(m)。

## 边界与验证

左闭右开决定了查询时左边用右插入点，右边用左插入点。列表切片写回可能搬动后续元素。

本地通过 1 组公开输入和 45 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

设计 · 线段树 · 有序集合

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
