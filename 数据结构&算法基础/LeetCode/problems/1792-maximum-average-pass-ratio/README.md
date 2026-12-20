# 1792. 最大平均通过率

[力扣中国站原题](https://leetcode.cn/problems/maximum-average-pass-ratio/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

把一定通过的额外学生分给各班，使所有班通过率的平均值最高。

## 用堆分配每次通过率增益最大的名额

某班通过人数 p、总人数 t 时，新增一人的增益为 (t−p)/(t(t+1))。堆中保存负增益，每次取增益最高的班更新，通过率已满的班不入堆。

## 为什么成立

同一班的未通过人数不变，分母随人数变大，后续增益只会下降。各班的增益序列都非递增，反复取当前最大项就能取得最大的 k 项且满足各序列先后顺序。

## Python 3 实现

```python
from heapq import heapify, heapreplace


class Solution:
    def maxAverageRatio(self, classes, extraStudents):
        heap = [((p - t) / (t * (t + 1)), t, p) for p, t in classes if p < t]
        if not heap:
            return 1.0
        heapify(heap)
        for _ in range(extraStudents):
            _, t, p = heap[0]
            heapreplace(heap, ((p - t) / ((t + 1) * (t + 2)), t + 1, p + 1))
        return 1 - sum((t - p) / t for _, t, p in heap) / len(classes)
```

时间为 O(n+k log(n+1))，k 为额外人数，辅助空间为 O(n)。

## 边界与验证

所有班都满分时直接返回一。最后用一减去平均未通过率，分母仍用全部班级数量。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

贪心 · 数组 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
