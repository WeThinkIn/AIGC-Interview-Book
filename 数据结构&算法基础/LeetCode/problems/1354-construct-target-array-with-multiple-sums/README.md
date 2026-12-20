# 1354. 多次求和构造目标数组

[力扣中国站原题](https://leetcode.cn/problems/construct-target-array-with-multiple-sums/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

判断能否从全一数组出发，反复把一项替换为当前数组总和得到目标。

## 逆向取模撤销连续求和操作

从目标倒推。最后修改的位置必是最大值，其前值为最大值减去其他项之和。连续修改同一项可合并为一次取模。

## 为什么成立

只要该项大于其他项之和，最后一步的位置就被唯一确定。取模后若余数为零且其余之和大于一，前一阶段无法由正整数构成。每次有效取模至少将总和缩为原来的三分之二。

## Python 3 实现

```python
from heapq import heapify, heapreplace


class Solution:
    def isPossible(self, target):
        if len(target) == 1:
            return target[0] == 1
        s = sum(target)
        heap = [-x for x in target]
        heapify(heap)
        while heap[0] < -1:
            largest = -heap[0]
            rest = s - largest
            if rest == 1:
                return True
            if largest <= rest:
                return False
            x = largest % rest
            if not x:
                return False
            heapreplace(heap, -x)
            s = rest + x
        return True
```

时间为 O(n+log S·log n)，S 为元素和，辅助空间为 O(n)。

## 边界与验证

其余之和为一时可以逐次减一到达初始状态。单元素数组的唯一可行值为一。

本地通过 3 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
