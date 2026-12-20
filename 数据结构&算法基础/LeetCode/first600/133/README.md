# 133. 克隆图

中等 · 算法 · [原题](https://leetcode.cn/problems/clone-graph/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../132/README.md) · [下一题](../134/README.md)

从给定图节点出发，深拷贝所有可达节点与它们的邻接关系。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/clone-graph/submissions/764037836/) | 22/22 | 60 ms | 23.20% | 19.7 MB | 11.60% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/clone-graph/submissions/764041649/) | 22/22 | 47 ms | 91.90% | 19.5 MB | 83.94% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 先登记节点副本，再补齐邻接边

把已发现的原节点映射到唯一的新节点。遍历原图的一条边时，若终点尚未登记就创建副本并排入待访问栈。随后把终点副本加入当前副本的邻接表。

### 为什么成立

每个节点在首次发现时登记，随后所有指向它的边都复用同一引用。边只在处理原起点时复制，因此节点与邻接关系均一一对应。

时间复杂度为 `O(V+E)`，辅助空间为 `O(V)`。

### 边界条件

图可能含环，创建副本必须早于沿边继续探索。空图返回空指针，孤立点也应复制。

### Python 3 · 基础解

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

## 用唯一节点编号直接寻址

按编号预留副本位置。首次遇到某个节点时就建副本并登记，随后把原节点追加到待遍历列表。

编号在题中唯一，每个原节点只入队一次。遍历一条邻接记录就连接对应的两个副本，相同节点始终共享同一副本，环也能保留。

时间为 O(V + E + U)，辅助空间为 O(V + U)，U 为编号上界 100。题设编号从 1 到 100，不要求连续。编号可重复的图应按节点对象建立映射。

### Python 3 · 对照解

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

## C++ 与 Java 的实现细节

以原节点对象的身份索引唯一副本。发现邻居时先登记副本再入队，遍历环时不会重复创建。期望时间 O(V+E)，不计输出空间 O(V)。

### C++

```cpp
class Solution {
public:
    Node* cloneGraph(Node* node) {
        if (!node) return nullptr;
        unordered_map<Node*, Node*> copy{{node, new Node(node->val)}};
        queue<Node*> q;
        q.push(node);
        while (!q.empty()) {
            auto p = q.front();
            q.pop();
            auto clone = copy.at(p);
            for (auto c : p->neighbors) {
                if (!copy.count(c)) {
                    copy[c] = new Node(c->val);
                    q.push(c);
                }
                clone->neighbors.push_back(copy.at(c));
            }
        }
        return copy.at(node);
    }
};
```

### Java

```java
class Solution {
    public Node cloneGraph(Node node) {
        if (node == null)
            return null;
        Map<Node, Node> copy = new IdentityHashMap<>();
        Deque<Node> q = new ArrayDeque<>();
        copy.put(node, new Node(node.val));
        q.add(node);
        while (!q.isEmpty()) {
            Node u = q.remove(), p = copy.get(u);
            for (Node v : u.neighbors) {
                if (!copy.containsKey(v)) {
                    copy.put(v, new Node(v.val));
                    q.add(v);
                }
                p.neighbors.add(copy.get(v));
            }
        }
        return copy.get(node);
    }
}
```

## 本地复核

基础解 通过 3 + 64 组、对照解 通过 3 + 64 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
