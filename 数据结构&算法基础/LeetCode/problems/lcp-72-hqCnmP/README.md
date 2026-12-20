# LCP 72. 补给马车

[力扣中国站原题](https://leetcode.cn/problems/hqCnmP/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

每次合并物资总量最小的一对相邻车，平局取最靠左者，直到车数变为原来的一半向下取整。

## 堆选最小相邻和，双向链表维护邻接

用数组记录存活车的左右邻居，最小堆按相邻和与原左下标排序。每次合并保留左车，只为它与两侧新邻居补入候选。

## 为什么成立

合并不改变剩余车辆的原始相对次序，因此原下标可以判断平局。只有接触合并点的相邻和会改变，检查端点仍相邻且数值相符即可淘汰旧记录。

## Python 3 实现

```python
from heapq import heapify, heappop, heappush


class Solution:
    def supplyWagon(self, supplies):
        n = len(supplies)
        left = [i - 1 for i in range(n)]
        right = [i + 1 for i in range(n)]
        heap = [(supplies[i] + supplies[i + 1], i, i + 1) for i in range(n - 1)]
        heapify(heap)
        for _ in range(n - n // 2):
            while True:
                value, i, j = heappop(heap)
                if right[i] == j and supplies[i] + supplies[j] == value:
                    break
            supplies[i] = value
            a, b = left[i], right[j]
            right[i] = b
            right[j] = -1
            if a >= 0:
                heappush(heap, (supplies[a] + value, a, i))
            if b < n:
                left[b] = i
                heappush(heap, (value + supplies[b], i, b))
        out = []
        u = 0
        while u < n:
            out.append(supplies[u])
            u = right[u]
        return out
```

时间为 O(n log n)，辅助空间为 O(n)。

## 边界与验证

失效车的右邻居设为 −1，堆中旧记录采用延迟删除。物资数组会就地改写。

本地通过 2 组公开输入和 203 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)



[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
