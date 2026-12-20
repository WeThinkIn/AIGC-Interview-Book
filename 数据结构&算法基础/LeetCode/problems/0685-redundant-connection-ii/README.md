# 685. 冗余连接 II

[力扣中国站原题](https://leetcode.cn/problems/redundant-connection-ii/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/redundant-connection-ii/submissions/764153107/)已核对 59/59 个用例。运行时间 3 ms，击败 **60.26%**，内存 19.4 MB，击败 48.72%。 [查看同语言对比](../../官方判题.md)

给有根树增加一条有向边后，删除输入中最后一条可使它恢复为树的边。

## 先找双父节点，再用并查集判环

记录指向同一孩子的两条边，暂时跳过出现较晚的一条。其余边按无向连接做并查集合并，判定是否仍形成环。

## 为什么成立

若存在双父节点，必须删去一条入边。跳过较晚边后无环就得到合法树，若仍有环只能删较早边。若没有双父节点，唯一多余结构是环，第一次合并失败的边就是环中输入最晚的边。

## Python 3 实现

```python
class Solution:
    def findRedundantDirectedConnection(self, edges):
        size = len(edges)
        incoming = [-1] * (size + 1)
        first = second = -1
        for i, (u, v) in enumerate(edges):
            if incoming[v] >= 0:
                first, second = incoming[v], i
            else:
                incoming[v] = i
        parent = list(range(size + 1))
        rank = [0] * (size + 1)

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i, (u, v) in enumerate(edges):
            if i == second:
                continue
            a, b = find(u), find(v)
            if a == b:
                return edges[first if first >= 0 else i]
            if rank[a] < rank[b]:
                a, b = b, a
            parent[b] = a
            if rank[a] == rank[b]:
                rank[a] += 1
        return edges[second]
```

时间为 O(n α(n))，辅助空间为 O(n)。

## 边界与验证

判环前先检查所有入边，避免在发现双父情况之前就提前返回。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 并查集 · 图

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
