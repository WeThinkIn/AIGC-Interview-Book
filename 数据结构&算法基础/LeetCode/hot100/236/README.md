# 236. 二叉树的最近公共祖先

Hot 100 · 第 49 题 · 二叉树

中等 · 算法 · [原题](https://leetcode.cn/problems/lowest-common-ancestor-of-a-binary-tree/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [Java 优化实例](../优化实例.md#change-236) · [上一题](../437/README.md) · [下一题](../124/README.md)

在普通二叉树中找出两个指定节点的最近公共祖先。

**数据范围与要求**　有 2 到 100,000 个节点，值互异且绝对值不超过 10⁹。两个目标是树中不同的节点，其中一个可以恰好是另一个的祖先。

Python 3 本次推荐[基础解](main.py)。与内存击败率最高的版本相比，时间击败率高 38.98 个百分点，内存击败率低 1.70 个百分点。若优先内存，可看[第三解](variant.py)。

C++ 本次推荐[第三解](extended.cpp)。时间击败率最高，内存击败率也不低于其他版本。

Java 本次推荐[对照解](Alternative.java)。时间击败率最高，内存击败率也不低于其他版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/lowest-common-ancestor-of-a-binary-tree/submissions/764028980/) | 33/33 | 145 ms | 54.41% | 46.6 MB | 98.23% |
| [Python 3 · 对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/lowest-common-ancestor-of-a-binary-tree/submissions/764032521/) | 33/33 | 147 ms | 47.50% | 45.6 MB | 99.19% |
| [Python 3 · 第三解](variant.py) | [官网通过](https://leetcode.cn/problems/lowest-common-ancestor-of-a-binary-tree/submissions/764235753/) | 33/33 | 161 ms | 15.43% | 44.4 MB | 99.93% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/lowest-common-ancestor-of-a-binary-tree/submissions/764173618/) | 33/33 | 117 ms | 6.45% | 59.1 MB | 6.38% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/lowest-common-ancestor-of-a-binary-tree/submissions/764184797/) | 33/33 | 75 ms | 40.37% | 42.6 MB | 96.87% |
| [C++ · 第三解](extended.cpp) | [官网通过](https://leetcode.cn/problems/lowest-common-ancestor-of-a-binary-tree/submissions/764237539/) | 33/33 | 71 ms | 64.98% | 39.9 MB | 99.78% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/lowest-common-ancestor-of-a-binary-tree/submissions/764173635/) | 33/33 | 41 ms | 5.20% | 60.4 MB | 99.54% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/lowest-common-ancestor-of-a-binary-tree/submissions/764184847/) | 33/33 | 13 ms | 99.80% | 59.1 MB | 99.62% |

</div>

## 后序合并两个目标的出现标记

用最低两位分别表示子树内是否包含 p 和 q。后序返回时合并孩子标记，再补上当前节点自身对应的标记。第一次得到二进制 11 时直接返回。

### 手推一例

输入为 `root = [8,4,12,2,6]`，`p = 4`，`q = 6`。树按层列出，null 表示空位。p 和 q 用节点值标识，实际传入对应的节点。

返回公共祖先节点，节点值为 `4`。

节点 4 本身就在从根到 6 的路径上。题目允许节点作为自己的祖先，因此最近的公共节点是 4，继续回退到根反而会越过答案。

### 为什么成立

祖先一定在后代之后合并标记。首次同时拥有两个目标的节点不存在同样包含两者的更低后代，因而就是最近公共祖先。已合并的孩子标记可以删除。

时间复杂度为 `O(n)`，辅助空间为 `O(h)`。

### 边界条件

按节点身份匹配目标。当 p 是 q 的祖先时，要把 p 自身也计入，不能只看左右孩子是否各有一个目标。

### 如何选解法

父指针表便于沿目标回溯，但要为所有已访问节点保存父亲。沿深度优先路径维护候选祖先，可以只存尚未探索完的部分。若某个目标本身就是另一个目标的祖先，答案应是这个目标节点。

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

## Python 3 · 用遍历路径定位分叉

第一次遇到目标时，把当前高度记为公共路径的长度。每次离开节点时，公共路径至多剩下栈中这些祖先，因而只需在回退时收短候选深度。遇到第二个目标即可返回路径上的候选节点。树中两个目标都存在，时间 O(n)，辅助空间 O(h)。

### Python 3 · 第三解

```python
class Solution:
    def lowestCommonAncestor(self, root, p, q):
        path = []
        last = None
        node = root
        common = 0
        while node or path:
            if node:
                if node is p or node is q:
                    if common:
                        return path[common - 1]
                    common = len(path) + 1
                path.append(node)
                node = node.left
            else:
                right = path[-1].right
                if right and right is not last:
                    node = right
                else:
                    last = path.pop()
                    if len(path) < common:
                        common = len(path)
```

## C++ 与 Java 的实现细节

用显式栈记录父节点，两个目标都已找到时停止探索。沿第一个目标标出整条祖先链，第二个目标向上遇到的首个标记就是最近公共祖先。期望时间 O(n)，空间 O(n)，不依赖递归深度。

### C++ · 基础解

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

## C++ · 只保留当前路径和公共祖先深度

显式栈只保留根到当前节点的路径。找到第一个目标时记下它在栈中的下标。回退经过候选节点时，候选也同步上移一层。遇到另一个目标时，当前候选就是两条路径仍然共享的最深节点。按节点身份比较，时间 O(n)，辅助空间 O(h)，不需要整棵树的父指针表。

### C++ · 对照解

```cpp
class Solution {
public:
    TreeNode* lowestCommonAncestor(TreeNode* root, TreeNode* p, TreeNode* q) {
        vector<TreeNode*> path;
        TreeNode* done = nullptr;
        int candidate = -1;
        while (root || !path.empty()) {
            if (root) {
                if (root == p || root == q) {
                    if (candidate >= 0) return path[candidate];
                    candidate = path.size();
                }
                path.push_back(root);
                root = root->left;
            } else {
                TreeNode* x = path.back();
                if (x->right && done != x->right) {
                    root = x->right;
                    continue;
                }
                done = x;
                path.pop_back();
                if (candidate == int(path.size())) --candidate;
            }
        }
        return nullptr;
    }
};
```

## C++ · 只记录还有右子树待访问的分叉点

按先序找两个目标。遇到只有一个孩子的节点，直接沿该孩子走。只有左右孩子都存在时，才把分叉点压栈，留待回头访问右子树。遇到第一个目标时把它暂定为答案，同时记住此时的栈长。每次弹栈后若栈长低于这个标记，说明刚离开含有第一个目标的左子树，候选祖先须上移到这个分叉点。第二个目标出现时，候选仍在两个目标的公共路径上，且离它们最近。时间 O(n)，辅助空间 O(b)，b 是同时等待进入右子树的分叉点数，最多等于树高。单链状的树无需积累路径栈。

### C++ · 第三解

```cpp
class Solution {
public:
    TreeNode* lowestCommonAncestor(TreeNode* root, TreeNode* p, TreeNode* q) {
        vector<TreeNode*> pending;
        TreeNode* answer = nullptr;
        size_t depth = 0;
        while (root) {
            if (root == p || root == q) {
                if (answer) return answer;
                answer = root;
                depth = pending.size();
            }
            if (root->left) {
                if (root->right) pending.push_back(root);
                root = root->left;
            } else if (root->right) {
                root = root->right;
            } else {
                if (pending.empty()) break;
                TreeNode* fork = pending.back();
                pending.pop_back();
                if (answer && pending.size() < depth) {
                    answer = fork;
                    depth = pending.size();
                }
                root = fork->right;
            }
        }
        return nullptr;
    }
};
```

## Java 实现

### Java · 基础解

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

## Java · 让候选节点随遍历路径回退

显式栈只保留根到当前节点的路径。找到第一个目标时记下它在栈中的下标。回退经过候选节点时，候选也同步上移一层。遇到另一个目标时，当前候选就是两条路径仍然共享的最深节点。按节点身份比较，时间 O(n)，辅助空间 O(h)，不需要整棵树的父指针表。

### Java · 对照解

```java
class Solution {
    public TreeNode lowestCommonAncestor(TreeNode root, TreeNode p, TreeNode q) {
        TreeNode[] path = new TreeNode[32];
        TreeNode done = null;
        int top = 0, candidate = -1;
        while (root != null || top != 0) {
            if (root != null) {
                if (root == p || root == q) {
                    if (candidate >= 0) return path[candidate];
                    candidate = top;
                }
                if (top == path.length) path = Arrays.copyOf(path, 2 * top);
                path[top++] = root;
                root = root.left;
            } else {
                TreeNode x = path[top - 1];
                if (x.right != null && done != x.right) {
                    root = x.right;
                    continue;
                }
                done = x;
                if (candidate == --top) --candidate;
            }
        }
        return null;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 3 + 45 组、Python 3 · 对照解 通过 3 + 46 组、Python 3 · 第三解 通过 3 + 45 组、C++ · 基础解 通过 3 + 9 组、C++ · 对照解 通过 3 + 9 组、C++ · 第三解 通过 3 + 9 组、Java · 基础解 通过 3 + 9 组、Java · 对照解 通过 3 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 23,020 组输入用于[专项测试](../check_trees.py)。在 Hot 100 目录运行 `python3 -B check_trees.py --only 236` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
