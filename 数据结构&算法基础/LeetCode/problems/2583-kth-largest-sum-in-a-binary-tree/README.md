# 2583. 二叉树中的第 K 大层和

[力扣中国站原题](https://leetcode.cn/problems/kth-largest-sum-in-a-binary-tree/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2501-2600.md)

求二叉树各层节点值之和中的第 k 大值。

## 分层遍历并维护最大的 k 个层和

按层收集下一层节点并计算本层总和。小根堆中最多保存 k 个层和，满后仅用更大的新层和替换堆顶。

## 为什么成立

每层处理结束时堆中保留已经出现的最大 k 项，因此层数足够时堆顶就是第 k 大值。

## Python 3 实现

```python
from heapq import heappush, heapreplace


class Solution:
    def kthLargestLevelSum(self, root, k):
        level = [root]
        q = []
        while level:
            nxt = []
            total = 0
            for x in level:
                total += x.val
                if x.left:
                    nxt.append(x.left)
                if x.right:
                    nxt.append(x.right)
            if len(q) < k:
                heappush(q, total)
            elif total > q[0]:
                heapreplace(q, total)
            level = nxt
        return q[0] if len(q) == k else -1
```

时间为 O(n+h log(k+1))，h 为层数，辅助空间为 O(w+min(h,k))，w 为最大层宽。

## 边界与验证

不同层的相同和可以重复入堆。总层数小于 k 时返回负一。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 广度优先搜索 · 二叉树 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
