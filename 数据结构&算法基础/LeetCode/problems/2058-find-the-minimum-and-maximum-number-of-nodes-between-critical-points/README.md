# 2058. 找出临界点之间的最小和最大距离

[力扣中国站原题](https://leetcode.cn/problems/find-the-minimum-and-maximum-number-of-nodes-between-critical-points/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

将链表内部严格大于或小于两侧的节点视为临界点，求任意两临界点之间的最小距离和最大距离。

## 只保存首个与最近的严格极值点

用相邻三个节点扫描链表。首次找到临界点时记住位置，之后每遇一个就和最近的临界点比较距离，同时更新末个位置。

## 为什么成立

位置按顺序递增，最小间隔必然出现在相邻两个临界点之间，最大间隔则由第一点和最后一点给出。

## Python 3 实现

```python
class Solution:
    def nodesBetweenCriticalPoints(self, head):
        a, b = head, head.next
        first = last = 0
        gap = float("inf")
        i = 1
        while b and b.next:
            c = b.next
            if a.val < b.val > c.val or a.val > b.val < c.val:
                if last:
                    gap = min(gap, i - last)
                else:
                    first = i
                last = i
            i += 1
            a, b = b, c
        return [-1, -1] if first == last else [gap, last - first]
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

相同数值构成的平台没有严格极值。零个或一个临界点时返回两个负一。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

链表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
