# 559. N 叉树的最大深度

简单 · 算法 · [原题](https://leetcode.cn/problems/maximum-depth-of-n-ary-tree/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../558/README.md) · [下一题](../560/README.md)

求 N 叉树中从根到最深叶节点的路径所含节点数量。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/maximum-depth-of-n-ary-tree/submissions/764144864/) | 38/38 | 60 ms | 45.62% | 20.4 MB | 94.43% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/maximum-depth-of-n-ary-tree/submissions/764161565/) | 38/38 | 56 ms | 70.82% | 20.4 MB | 95.23% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 显式携带节点所在的深度

从根节点深度一开始，将每个孩子连同父节点深度加一放入栈中，保存访问到的最大深度。

### 为什么成立

每个非根节点都有唯一的父节点，深度由父节点唯一确定。所有节点均被访问一次，最大深度必在某个叶节点取得。

时间复杂度为 `O(n)`，辅助空间为 `O(n) 最坏情况`。

### 边界条件

空树深度为零，只有根的树深度为一。显式栈可以处理很深的单链。

### Python 3 · 基础解

```python
class Solution:
    def maxDepth(self, root):
        if not root:
            return 0
        stack = [(root, 1)]
        height = 0
        while stack:
            node, depth = stack.pop()
            if depth > height:
                height = depth
            node_depth = depth + 1
            stack.extend((v, node_depth) for v in node.children)
        return height
```

## 按整层批量扩展孩子列表

只保存本层节点和下一层节点。每个节点一次性加入全部孩子，每处理完一个非空层就把深度加一。

初始层只含根，当前层所有节点的孩子恰好组成下一层。非空层的数目等于从根到最深叶子的节点数。

时间为 O(n)，辅助空间为 O(w)，w 为最大层宽。空树没有非空层，返回零。显式分层不受递归深度限制。

### Python 3 · 对照解

```python
class Solution:
    def maxDepth(self, root):
        level = [root] if root else []
        depth = 0
        while level:
            nxt = []
            for x in level:
                if x.children:
                    nxt.extend(x.children)
            depth += 1
            level = nxt
        return depth
```

## C++ 与 Java 的实现细节

按层处理孩子节点，每次取出完整一层后深度加一。空树深度为零。时间 O(n)，队列空间 O(最大层宽)。

### C++

```cpp
class Solution {
public:
    int maxDepth(Node* root) {
        if (!root) return 0;
        queue<Node*> q;
        q.push(root);
        int depth = 0;
        while (!q.empty()) {
            int k = q.size();
            depth++;
            while (k--) {
                auto p = q.front();
                q.pop();
                for (auto c : p->children)
                    q.push(c);
            }
        }
        return depth;
    }
};
```

### Java

```java
class Solution {
    public int maxDepth(Node root) {
        if (root == null) return 0;
        Deque<Node> q = new ArrayDeque<>();
        q.add(root);
        int depth = 0;
        while (!q.isEmpty()) {
            int k = q.size();
            depth++;
            while (k-- > 0) {
                Node p = q.remove();
                if (p.children != null) q.addAll(p.children);
            }
        }
        return depth;
    }
}
```

## 本地复核

基础解 通过 2 + 47 组、对照解 通过 2 + 47 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
