# 236. 二叉树的最近公共祖先

中等 · 算法 · [原题](https://leetcode.cn/problems/lowest-common-ancestor-of-a-binary-tree/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../235/README.md) · [下一题](../237/README.md)

在普通二叉树中找两个给定节点的最近公共祖先，允许其中一个节点就是答案。

Python 3 推荐先看[基础解](main.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/lowest-common-ancestor-of-a-binary-tree/submissions/764028980/) | 33/33 | 145 ms | 54.41% | 46.6 MB | 98.23% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/lowest-common-ancestor-of-a-binary-tree/submissions/764032521/) | 33/33 | 147 ms | 47.50% | 45.6 MB | 99.19% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 后序合并两个目标的出现标记

用最低两位分别表示子树内是否包含 p 和 q。后序返回时合并孩子标记，再补上当前节点自身对应的标记。第一次得到二进制 11 时直接返回。

### 为什么成立

祖先一定在后代之后合并标记。首次同时拥有两个目标的节点不存在同样包含两者的更低后代，因而就是最近公共祖先。已合并的孩子标记可以删除。

时间复杂度为 `O(n)`，辅助空间为 `O(h)`。

### 边界条件

按节点身份匹配目标。当 p 是 q 的祖先时，要把 p 自身也计入，不能只看左右孩子是否各有一个目标。

### Python 3 · 基础解

```python
class Solution:
    def lowestCommonAncestor(self, root, p, q):
        stack = [(root, False)]
        mask = {}
        while stack:
            node, done = stack.pop()
            if not done:
                stack.append((node, True))
                if node.right:
                    stack.append((node.right, False))
                if node.left:
                    stack.append((node.left, False))
                continue
            bits = mask.pop(node.left, 0) | mask.pop(node.right, 0)
            if node is p:
                bits |= 1
            if node is q:
                bits |= 2
            if bits == 3:
                return node
            mask[node] = bits
```

## 遇齐两个节点后沿父指针回溯

遍历到两个目标都已有父指针时停止。保存第一个目标到根的整条路径，沿第二个目标的父指针回溯，第一次命中的节点就是答案。

根到两个节点的路径有一个公共前缀。第二条路径逆向经过的第一个公共节点，正好是这个前缀的末端。

时间为 期望 O(n)，辅助空间为 O(n)。两个节点保证存在。相对后序遍历可能更早停止，但父指针表需要保存已发现的节点。

### Python 3 · 对照解

```python
class Solution:
    def lowestCommonAncestor(self, root, p, q):
        parent = {root: None}
        stack = [root]
        while p not in parent or q not in parent:
            node = stack.pop()
            if node.right:
                parent[node.right] = node
                stack.append(node.right)
            if node.left:
                parent[node.left] = node
                stack.append(node.left)
        ancestors = set()
        while p:
            ancestors.add(p)
            p = parent[p]
        while q not in ancestors:
            q = parent[q]
        return q
```

## C++ 与 Java 的实现细节

用显式栈记录父节点，两个目标都已找到时停止探索。沿第一个目标标出整条祖先链，第二个目标向上遇到的首个标记就是最近公共祖先。期望时间 O(n)，空间 O(n)，不依赖递归深度。

### C++

```cpp
class Solution {
public:
    TreeNode* lowestCommonAncestor(TreeNode* root, TreeNode* p, TreeNode* q) {
        unordered_map<TreeNode*, TreeNode*> parent{{root, nullptr}};
        vector<TreeNode*> todo{root};
        while (!parent.count(p) || !parent.count(q)) {
            auto x = todo.back();
            todo.pop_back();
            for (auto y : {x->left, x->right})
                if (y) {
                    parent[y] = x;
                    todo.push_back(y);
                }
        }
        unordered_set<TreeNode*> path;
        for (auto x = p; x; x = parent[x]) path.insert(x);
        while (!path.count(q)) q = parent[q];
        return q;
    }
};
```

### Java

```java
class Solution {
    public TreeNode lowestCommonAncestor(TreeNode root, TreeNode p, TreeNode q) {
        Map<TreeNode, TreeNode> parent = new IdentityHashMap<>();
        parent.put(root, null);
        Deque<TreeNode> todo = new ArrayDeque<>();
        todo.push(root);
        while (!parent.containsKey(p) || !parent.containsKey(q)) {
            TreeNode x = todo.pop();
            if (x.left != null) {
                parent.put(x.left, x);
                todo.push(x.left);
            }
            if (x.right != null) {
                parent.put(x.right, x);
                todo.push(x.right);
            }
        }
        Set<TreeNode> path = Collections.newSetFromMap(new IdentityHashMap<>());
        for (TreeNode x = p; x != null; x = parent.get(x)) path.add(x);
        while (!path.contains(q)) q = parent.get(q);
        return q;
    }
}
```

## 本地复核

基础解 通过 3 + 45 组、对照解 通过 3 + 46 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
