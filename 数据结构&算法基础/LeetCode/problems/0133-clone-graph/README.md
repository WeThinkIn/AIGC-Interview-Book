# 133. 克隆图

[力扣中国站原题](https://leetcode.cn/problems/clone-graph/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0101-0200.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/clone-graph/submissions/764041649/)已核对 22/22 个用例。运行时间 47 ms，击败 **91.90%**，内存 19.5 MB，击败 83.94%。 [查看同语言对比](../../官方判题.md)

从给定图节点出发，深拷贝所有可达节点与它们的邻接关系。

## 先登记节点副本，再补齐邻接边

把已发现的原节点映射到唯一的新节点。遍历原图的一条边时，若终点尚未登记就创建副本并排入待访问栈。随后把终点副本加入当前副本的邻接表。

## 为什么成立

每个节点在首次发现时登记，随后所有指向它的边都复用同一引用。边只在处理原起点时复制，因此节点与邻接关系均一一对应。

## Python 3 实现

```python
class Solution:
    def cloneGraph(self, node):
        if not node:
            return None
        copies = {node: Node(node.val)}
        todo = [node]
        while todo:
            src = todo.pop()
            adj = copies[src].neighbors
            for dst in src.neighbors:
                if dst not in copies:
                    copies[dst] = Node(dst.val)
                    todo.append(dst)
                adj.append(copies[dst])
        return copies[node]
```

时间为 O(V+E)，辅助空间为 O(V)。

## 对照实现 · 用唯一节点编号直接寻址

按编号预留副本位置。首次遇到某个节点时就建副本并登记，随后把原节点追加到待遍历列表。

编号在题中唯一，每个原节点只入队一次。遍历一条邻接记录就连接对应的两个副本，相同节点始终共享同一副本，环也能保留。

时间为 O(V + E + U)，辅助空间为 O(V + U)，U 为编号上界 100。题设编号从 1 到 100，不要求连续。编号可重复的图应按节点对象建立映射。

```python
class Solution:
    def cloneGraph(self, node):
        if node is None:
            return None
        copies = [None] * 101
        copies[node.val] = Node(node.val)
        pending = [node]
        for source in pending:
            neighbors = copies[source.val].neighbors
            for nxt in source.neighbors:
                v = nxt.val
                if copies[v] is None:
                    copies[v] = Node(v)
                    pending.append(nxt)
                neighbors.append(copies[v])
        return copies[node.val]
```

## 边界与验证

图可能含环，创建副本必须早于沿边继续探索。空图返回空指针，孤立点也应复制。

本地通过 3 组公开输入和 64 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

深度优先搜索 · 广度优先搜索 · 图 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
