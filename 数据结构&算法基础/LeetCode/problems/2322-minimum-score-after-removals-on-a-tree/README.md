# 2322. 从树中删除边的最小分数

[力扣中国站原题](https://leetcode.cn/problems/minimum-score-after-removals-on-a-tree/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2301-2400.md)

从树中移除两条边得到三个分量，求三组节点异或值的最大值减最小值能有多小。

## 用深度优先序和子树异或值区分两种断边关系

任选根后用每条边的子节点代表它。按深度优先序计算子树大小和异或值，枚举两个非根节点，根据第二个位置是否落在第一个子树区间内选择异或公式。

## 为什么成立

深度优先序使每棵子树对应一个连续区间。两棵子树要么嵌套，要么互不相交。嵌套时从外层异或中消去内层，分离时从全树异或中分别消去两棵子树，就得到三个互斥分量。

## Python 3 实现

```python
class Solution:
    def minimumScore(self, nums, edges):
        n = len(nums)
        graph = [[] for _ in nums]
        for u, v in edges:
            graph[u].append(v)
            graph[v].append(u)
        parent = [-1] * n
        order = []
        stack = [0]
        while stack:
            u = stack.pop()
            order.append(u)
            for v in graph[u]:
                if v != parent[u]:
                    parent[v] = u
                    stack.append(v)
        size = [1] * n
        sub = nums.copy()
        for i in range(n - 1, 0, -1):
            u = order[i]
            p = parent[u]
            sub[p] ^= sub[u]
            size[p] += size[u]
        total = sub[0]
        best = float("inf")
        for i in range(1, n - 1):
            u = order[i]
            s = sub[u]
            for j in range(i + 1, n):
                b = sub[order[j]]
                if j < i + size[u]:
                    a, c = s ^ b, total ^ s
                else:
                    a, c = s, total ^ s ^ b
                diff = max(a, b, c) - min(a, b, c)
                if diff < best:
                    best = diff
                    if not best:
                        return 0
        return best
```

时间为 O(n²)，辅助空间为 O(n)。

## 边界与验证

根没有父边，不能作为切断对象。差值达到零时已不可能更小，迭代遍历可处理链状树。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 树 · 深度优先搜索 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
