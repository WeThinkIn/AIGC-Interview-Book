# 1519. 子树中标签相同的节点数

[力扣中国站原题](https://leetcode.cn/problems/number-of-nodes-in-the-sub-tree-with-the-same-label/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1501-1600.md)

对以零为根的树，计算每个节点的子树中与它标签相同的节点数。

## 比较进出子树时的累计标签计数

用显式栈安排进入与退出两类事件。进入前记录目标字母的累计出现次数，退出时减去此前记录。

## 为什么成立

深度优先遍历在节点进入和退出之间恰好访问它整棵子树中的所有节点。全局计数只增不减，两次快照之差恰好排除早先访问的其他子树。

## Python 3 实现

```python
class Solution:
    def countSubTrees(self, n, edges, labels):
        adj = [[] for _ in range(n)]
        for a, b in edges:
            adj[a].append(b)
            adj[b].append(a)
        count = [0] * 26
        ans = [0] * n
        stack = [(0, -1)]
        while stack:
            u, p = stack.pop()
            if u < 0:
                v = ~u
                ans[v] = count[ord(labels[v]) - 97] - ans[v]
                continue
            key = ord(labels[u]) - 97
            ans[u] = count[key]
            count[key] += 1
            stack.append((~u, p))
            for v in adj[u]:
                if v != p:
                    stack.append((v, u))
        return ans
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

以按位取反的负编号表示退出事件，零号根也能正确区分。节点自身必须计入。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
