# 1942. 最小未被占据椅子的编号

[力扣中国站原题](https://leetcode.cn/problems/the-number-of-the-smallest-unoccupied-chair/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1901-2000.md)

每人到达时选择编号最小的空椅，求指定朋友坐在哪个位置。

## 按离开时间和空椅编号分别维护最小堆

只保留不晚于指定朋友到达的记录并排序。每次有人到达就先归还所有已离开者的椅子，优先取归还椅子的最小编号，否则启用新编号。

## 为什么成立

已归还的编号都小于从未分配的编号，比较它们的堆顶就能拿到最小空椅。到达时间互异，处理到目标时即已确定其结果。

## Python 3 实现

```python
from heapq import heappush, heappop


class Solution:
    def smallestChair(self, times, targetFriend):
        deadline = times[targetFriend][0]
        chairs = []
        busy = []
        next_id = 0
        for arrive, leave in sorted(t for t in times if t[0] <= deadline):
            while busy and busy[0][0] <= arrive:
                heappush(chairs, heappop(busy)[1])
            if chairs:
                seat = heappop(chairs)
            else:
                seat = next_id
                next_id += 1
            if arrive == deadline:
                return seat
            heappush(busy, (leave, seat))
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

离开和到达在同一时刻时椅子可立即复用。编号从零开始。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 哈希表 · 堆（优先队列）

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
