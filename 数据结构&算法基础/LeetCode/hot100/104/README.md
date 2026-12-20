# 104. 二叉树的最大深度

Hot 100 · 第 37 题 · 二叉树

简单 · 算法 · [原题](https://leetcode.cn/problems/maximum-depth-of-binary-tree/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../94/README.md) · [下一题](../226/README.md)

求二叉树从根节点到最远叶节点路径上的节点个数。

**数据范围与要求**　有 0 到 10,000 个节点，节点值在 −100 到 100 之间。深度按节点个数计，空树为 0，单链形的树最深可达 10,000 层。

Python 3 本次推荐[基础解](main.py)。时间击败率最高，内存击败率也不低于其他版本。

C++ 本次推荐[基础解](solution.cpp)。时间击败率并列最高，按内存击败率选出。

Java 本次推荐[对照解](Alternative.java)。与内存击败率最高的版本相比，时间击败率高 91.29 个百分点，内存击败率低 16.29 个百分点。若优先内存，可看[基础解](Solution.java)。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/maximum-depth-of-binary-tree/submissions/764028400/) | 40/40 | 0 ms | 100.00% | 21.7 MB | 94.39% |
| [Python 3 · 对照解](variant.py) | [官网通过](https://leetcode.cn/problems/maximum-depth-of-binary-tree/submissions/764233878/) | 40/40 | 1 ms | 76.38% | 21.9 MB | 89.79% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/maximum-depth-of-binary-tree/submissions/764171236/) | 40/40 | 0 ms | 100.00% | 21.5 MB | 98.12% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/maximum-depth-of-binary-tree/submissions/764233911/) | 40/40 | 0 ms | 100.00% | 21.8 MB | 49.94% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/maximum-depth-of-binary-tree/submissions/764171285/) | 40/40 | 3 ms | 8.71% | 46.3 MB | 53.60% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/maximum-depth-of-binary-tree/submissions/764184741/) | 40/40 | 0 ms | 100.00% | 46.4 MB | 37.31% |

</div>

## 在显式栈里携带深度

把根及深度 1 入栈。每次取出一个节点，更新最大深度，再把非空孩子和父深度加一压入栈。

### 手推一例

输入为 `root = [8,4,9,null,6,null,null,5]`。树按层列出，null 表示空位。

输出 `4`。

最长路径是 8 → 4 → 6 → 5。它经过三条边、四个节点，最大深度按节点个数计为 4。

### 为什么成立

每个节点只有一条从根到它的路径，入栈深度因此等于真实深度。遍历所有节点后，最大值一定落在最深叶节点上。h 表示树高。

时间复杂度为 `O(n)`，辅助空间为 `O(h)`。

### 边界条件

空树深度为零，单节点树为一。显式栈能处理远超过默认递归深度的单链树。

### 如何选解法

层序遍历需要容纳最宽的一层，深度优先只需保留尚未处理的路径。完全二叉树的末层可有约一半的节点，单链树每层却只有一个节点。选择遍历方式时，树高和最大层宽比单看总节点数更有用。

### Python 3 · 基础解

```python
class Solution:
    def maxDepth(self, root):
        if not root:
            return 0
        stack = [(root, 1)]
        depth = 0
        while stack:
            node, d = stack.pop()
            if d > depth:
                depth = d
            if node.left:
                stack.append((node.left, d + 1))
            if node.right:
                stack.append((node.right, d + 1))
        return depth
```

## Python 3 · 按层计数得到最大深度

逐层收集下一层的所有孩子，每处理完一层就把深度加一。最后一个非空层处理结束时，累计层数等于最大深度。时间 O(n)，辅助空间 O(w)，w 为最大层宽。对于退化为链表的树，队列只需常量空间。

### Python 3 · 对照解

```python
class Solution:
    def maxDepth(self, root):
        level = [root] if root else []
        depth = 0
        while level:
            children = []
            for p in level:
                if p.left:
                    children.append(p.left)
                if p.right:
                    children.append(p.right)
            depth += 1
            level = children
        return depth
```

## C++ 与 Java 的实现细节

C++ 用显式栈携带深度，空间 O(h)。Java 按层出队统计层数，空间 O(w)。两种实现都在 O(n) 时间内遍历每个节点一次，避免深树递归。

### C++ · 基础解

```cpp
class Solution {
public:
    int maxDepth(TreeNode* root) {
        if (!root) return 0;
        vector<pair<TreeNode*, int>> stack{{root, 1}};
        int depth = 0;
        while (!stack.empty()) {
            auto [u, d] = stack.back();
            stack.pop_back();
            depth = max(depth, d);
            if (u->left) stack.emplace_back(u->left, d + 1);
            if (u->right) stack.emplace_back(u->right, d + 1);
        }
        return depth;
    }
};
```

## C++ · 按层计数得到最大深度

逐层收集下一层的所有孩子，每处理完一层就把深度加一。最后一个非空层处理结束时，累计层数等于最大深度。时间 O(n)，辅助空间 O(w)，w 为最大层宽。对于退化为链表的树，队列只需常量空间。

### C++ · 对照解

```cpp
class Solution {
public:
    int maxDepth(TreeNode* root) {
        if (!root) return 0;
        queue<TreeNode*> q;
        q.push(root);
        int depth = 0;
        while (!q.empty()) {
            ++depth;
            for (int rest = q.size(); rest; --rest) {
                auto u = q.front();
                q.pop();
                if (u->left) q.push(u->left);
                if (u->right) q.push(u->right);
            }
        }
        return depth;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    public int maxDepth(TreeNode root) {
        if (root == null)
            return 0;
        Deque<TreeNode> q = new ArrayDeque<>();
        q.add(root);
        int depth = 0;
        while (!q.isEmpty()) {
            depth++;
            for (int n = q.size(); n > 0; n--) {
                TreeNode x = q.remove();
                if (x.left != null)
                    q.add(x.left);
                if (x.right != null)
                    q.add(x.right);
            }
        }
        return depth;
    }
}
```

## Java · 先沿单链向下，再分开处理两棵子树

沿途若只有一个孩子，直接把当前深度加一后继续走。遇到分叉才递归，取左右两条路径中更深的一条。递归达到 128 层时改用显式栈，只记录待访问的右子树和它的绝对深度。整棵树的每个节点只访问一次，时间 O(n)，辅助空间 O(h)。在一万层的单链上不再为每一层创建栈帧。

### Java · 对照解

```java
class Solution {
    private int visit(TreeNode node, int depth, int budget) {
        while (node != null) {
            if (node.left != null && node.right != null) {
                if (budget == 0) return remaining(node, depth);
                return Math.max(visit(node.left, depth + 1, budget - 1),
                    visit(node.right, depth + 1, budget - 1));
            }
            ++depth;
            node = node.left != null ? node.left : node.right;
        }
        return depth;
    }
    private int remaining(TreeNode node, int depth) {
        TreeNode[] deferred = new TreeNode[16];
        int[] levels = new int[16];
        int used = 0, best = depth;
        while (node != null || used > 0) {
            if (node == null) {
                node = deferred[--used];
                depth = levels[used];
            }
            best = Math.max(best, ++depth);
            if (node.left != null && node.right != null) {
                if (used == deferred.length) {
                    deferred = Arrays.copyOf(deferred, used * 2);
                    levels = Arrays.copyOf(levels, used * 2);
                }
                deferred[used] = node.right;
                levels[used++] = depth;
            }
            node = node.left != null ? node.left : node.right;
        }
        return best;
    }
    public int maxDepth(TreeNode root) {
        return visit(root, 0, 128);
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 45 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 626 组输入用于[专项测试](../check_domains.py)。在 Hot 100 目录运行 `python3 -B check_domains.py --only 104` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
