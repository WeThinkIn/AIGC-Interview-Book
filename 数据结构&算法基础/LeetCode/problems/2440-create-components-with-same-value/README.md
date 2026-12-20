# 2440. 创建价值相同的连通块

[力扣中国站原题](https://leetcode.cn/problems/create-components-with-same-value/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

从正点权树中删除尽量多的边，使每个剩余连通块的点权和相同。

## 枚举目标分块数并从叶子向上收拢未满部分

分块数必须整除总和，且每块至少能容纳最大节点。按分块数从大到小尝试，逆序遍历树，某节点下方剩余价值已满就独立成块，不满则向父节点上交。

## 为什么成立

固定每块目标后，未满的子树只能通过父边与外面连通，刚好满的子树因点权为正不能再向上合并。任何一步超额都无法补救，完整遍历成功说明存在这种划分。

## Python 3 实现

```python
class Solution:
    def componentValue(self, nums, edges):
        n = len(nums)
        graph = [[] for _ in nums]
        for a, b in edges:
            graph[a].append(b)
            graph[b].append(a)
        order = [0]
        parent = [-1] * n
        for u in order:
            for v in graph[u]:
                if v != parent[u]:
                    parent[v] = u
                    order.append(v)
        total = sum(nums)
        for pieces in range(total // max(nums), 1, -1):
            if total % pieces:
                continue
            goal = total // pieces
            weights = nums.copy()
            for u in reversed(order):
                if weights[u] > goal:
                    break
                if weights[u] < goal and u:
                    weights[parent[u]] += weights[u]
            else:
                if weights[0] == goal:
                    return pieces - 1
        return 0
```

时间为 O(n τ(S) + n)，S 为总和，τ(S) 为因数个数，辅助空间为 O(n)。

## 边界与验证

第一种可行的分块数就是最大值，删除边数比块数少一。整棵树保留总是合法。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
