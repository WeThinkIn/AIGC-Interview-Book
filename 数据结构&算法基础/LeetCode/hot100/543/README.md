# 543. 二叉树的直径

Hot 100 · 第 40 题 · 二叉树

简单 · 算法 · [原题](https://leetcode.cn/problems/diameter-of-binary-tree/) · [Hot 100 目录](../README.md) · [验证记录](verification.json) · [上一题](../101/README.md) · [下一题](../102/README.md)

求树中任意两节点间最长简单路径所包含的边数。

**数据范围与要求**　树有 1 到 10,000 个节点，节点值在 −100 到 100 之间。直径按边数计，路径可以不经过根，单节点树的直径为 0。

Python 3 本次推荐[对照解](alternative.py)。时间击败率最高，内存击败率也不低于其他版本。

C++ 本次推荐[基础解](solution.cpp)。时间击败率并列最高，按内存击败率选出。

Java 本次推荐[基础解](Solution.java)。与内存击败率最高的版本相比，时间击败率高 95.24 个百分点，内存击败率低 94.64 个百分点。若优先内存，可看[对照解](Alternative.java)。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3 · 基础解](main.py) | [官网通过](https://leetcode.cn/problems/diameter-of-binary-tree/submissions/764028534/) | 106/106 | 4 ms | 55.69% | 21.8 MB | 67.27% |
| [Python 3 · 对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/diameter-of-binary-tree/submissions/764032726/) | 106/106 | 3 ms | 87.61% | 21.4 MB | 99.98% |
| [Python 3 · 第三解](variant.py) | [官网通过](https://leetcode.cn/problems/diameter-of-binary-tree/submissions/764236631/) | 106/106 | 5 ms | 34.51% | 22.2 MB | 5.01% |
| [C++ · 基础解](solution.cpp) | [官网通过](https://leetcode.cn/problems/diameter-of-binary-tree/submissions/764186150/) | 106/106 | 0 ms | 100.00% | 23.1 MB | 84.88% |
| [C++ · 对照解](alternative.cpp) | [官网通过](https://leetcode.cn/problems/diameter-of-binary-tree/submissions/764236645/) | 106/106 | 0 ms | 100.00% | 24.2 MB | 5.02% |
| [Java · 基础解](Solution.java) | [官网通过](https://leetcode.cn/problems/diameter-of-binary-tree/submissions/764186197/) | 106/106 | 1 ms | 99.99% | 47.2 MB | 5.04% |
| [Java · 对照解](Alternative.java) | [官网通过](https://leetcode.cn/problems/diameter-of-binary-tree/submissions/764236668/) | 106/106 | 3 ms | 4.75% | 45.8 MB | 99.68% |

</div>

## 后序合并两条向下的最长链

后序遍历时保留孩子的子树高度。在当前节点，左高加右高是经过它的最长路径边数，向父节点只能上交一侧较高的高度加一。

### 手推一例

输入为 `root = [1,2,null,3,4,5,null,null,6]`。树按层列出，null 表示空位。

输出 `4`。

在节点 2 处，左边向下可以走到 5，右边可以走到 6，各走两条边。因此 5 → 3 → 2 → 4 → 6 的长度是 4。这条最长路径没有经过根节点 1。

### 为什么成立

每条简单路径都有唯一的最高节点，两端分别位于该节点两侧或有一端就是它自身。遍历所有最高节点即可覆盖最优路径。合并后删除两个孩子的高度记录，只保留仍需使用的结果。

时间复杂度为 `O(n)`，辅助空间为 `O(h)`。

### 边界条件

路径不一定经过根。高度按节点数记录，而直径按边数记录，单节点树的答案是零。

### 如何选解法

同时计算高度和直径可以让每个节点只结算一次。若每次尝试一条穿过当前根的路径都重新计算子树高度，单链上会退化到 O(n²)。显式的后序栈可以保留未完成的左右高度，也能避开递归深度限制。

### Python 3 · 基础解

```python
class Solution:
    def diameterOfBinaryTree(self, root):
        best = 0
        stack = [(root, False)] if root else []
        heights = {}
        while stack:
            node, done = stack.pop()
            if not done:
                stack.append((node, True))
                if node.right:
                    stack.append((node.right, False))
                if node.left:
                    stack.append((node.left, False))
                continue
            left = heights.pop(node.left, 0)
            right = heights.pop(node.right, 0)
            best = max(best, left + right)
            heights[node] = 1 + max(left, right)
        return best
```

## 把后序高度保存在连续栈中

按根、右、左记录节点，反向遍历。若有右孩子则先弹出右高，再按相同方式取出左高。用高度和更新直径，压入当前树高。

反向序列中每棵子树连续出现，收束为唯一高度。每条路径都会在其最高点被考察一次，该点左右两侧能达到的最长距离之和就是候选值。

时间为 O(n)，辅助空间为 O(n)。高度按节点计数，直径按边计数。整棵树的顺序表换掉了主实现对高度字典的访问。

### Python 3 · 对照解

```python
class Solution:
    def diameterOfBinaryTree(self, root):
        if not root:
            return 0
        todo = [root]
        order = []
        while todo:
            node = todo.pop()
            order.append(node)
            if node.left:
                todo.append(node.left)
            if node.right:
                todo.append(node.right)
        depth = []
        best = 0
        for node in reversed(order):
            right = depth.pop() if node.right else 0
            left = depth.pop() if node.left else 0
            if left + right > best:
                best = left + right
            depth.append(1 + (left if left > right else right))
        return best
```

## Python 3 · 普通路径递归，深路径只保存尚未结算的高度

节点返回向下的高度，经过它的路径边数是左右高度之和。深度到 256 后使用显式后序栈，子树高度按后进先出的顺序保存在独立栈中，用完即弹出。时间 O(n)，辅助空间 O(h)。

### Python 3 · 第三解

```python
class Solution:
    def diameterOfBinaryTree(self, root):
        best = 0

        def deep(root):
            nonlocal best
            stack = [(root, False)]
            vals = []
            while stack:
                p, done = stack.pop()
                if done:
                    b = vals.pop() if p.right else 0
                    a = vals.pop() if p.left else 0
                    if a + b > best:
                        best = a + b
                    vals.append(1 + (a if a > b else b))
                else:
                    stack.append((p, True))
                    if p.right:
                        stack.append((p.right, False))
                    if p.left:
                        stack.append((p.left, False))
            return vals[0]

        def dfs(p, d):
            nonlocal best
            if d == 256:
                return deep(p)
            a = dfs(p.left, d + 1) if p.left else 0
            b = dfs(p.right, d + 1) if p.right else 0
            if a + b > best:
                best = a + b
            return 1 + (a if a > b else b)

        if root:
            dfs(root, 0)
        return best
```

## C++ 与 Java 的实现细节

向上返回从当前节点向下的最大节点数，两侧高度相加正好是经过当前节点的最长路径边数。遍历中更新最大值，时间 O(n)，栈空间 O(h)。

### C++ · 基础解

```cpp
class Solution {
    int depth(TreeNode* p, int& best) {
        if (!p) return 0;
        int l = depth(p->left, best), r = depth(p->right, best);
        best = max(best, l + r);
        return 1 + max(l, r);
    }

public:
    int diameterOfBinaryTree(TreeNode* root) {
        int best = 0;
        depth(root, best);
        return best;
    }
};
```

## C++ · 用显式栈保存后序遍历的左右高度

每一帧依次访问左子树、右子树，最后汇总高度。弹出时更新全局直径，并把较高一侧的高度加一传给父节点。每帧最多推进三个阶段，时间 O(n)，辅助空间 O(h)，h 是树高。长链形状也不会耗尽递归调用栈。

### C++ · 对照解

```cpp
class Solution {
public:
    int diameterOfBinaryTree(TreeNode* root) {
        if (!root) return 0;
        struct Frame {
            TreeNode* node;
            int stage = 0, left = 0, right = 0;
        };
        vector<Frame> path{{root}};
        int best = 0;
        while (!path.empty()) {
            Frame& f = path.back();
            if (f.stage == 0) {
                ++f.stage;
                if (f.node->left) path.push_back({f.node->left});
            } else if (f.stage == 1) {
                ++f.stage;
                if (f.node->right) path.push_back({f.node->right});
            } else {
                best = max(best, f.left + f.right);
                int height = 1 + max(f.left, f.right);
                path.pop_back();
                if (!path.empty()) {
                    auto& parent = path.back();
                    if (parent.stage == 1)
                        parent.left = height;
                    else
                        parent.right = height;
                }
            }
        }
        return best;
    }
};
```

## Java 实现

### Java · 基础解

```java
class Solution {
    private int depth(TreeNode p, int[] best) {
        if (p == null)
            return 0;
        int a = depth(p.left, best), b = depth(p.right, best);
        best[0] = Math.max(best[0], a + b);
        return 1 + Math.max(a, b);
    }
    public int diameterOfBinaryTree(TreeNode root) {
        int[] best = {0};
        depth(root, best);
        return best[0];
    }
}
```

## Java · 用显式栈保存后序遍历的左右高度

每一帧依次访问左子树、右子树，最后汇总高度。弹出时更新全局直径，并把较高一侧的高度加一传给父节点。每帧最多推进三个阶段，时间 O(n)，辅助空间 O(h)，h 是树高。长链形状也不会耗尽递归调用栈。

### Java · 对照解

```java
class Solution {
    private static class Frame {
        TreeNode node;
        int stage, left, right;
        Frame(TreeNode node) {
            this.node = node;
        }
    }
    public int diameterOfBinaryTree(TreeNode root) {
        if (root == null) return 0;
        int best = 0;
        Deque<Frame> path = new ArrayDeque<>();
        path.push(new Frame(root));
        while (!path.isEmpty()) {
            Frame f = path.peek();
            if (f.stage == 0) {
                ++f.stage;
                if (f.node.left != null) path.push(new Frame(f.node.left));
            } else if (f.stage == 1) {
                ++f.stage;
                if (f.node.right != null) path.push(new Frame(f.node.right));
            } else {
                best = Math.max(best, f.left + f.right);
                int height = 1 + Math.max(f.left, f.right);
                path.pop();
                if (!path.isEmpty()) {
                    Frame parent = path.peek();
                    if (parent.stage == 1)
                        parent.left = height;
                    else
                        parent.right = height;
                }
            }
        }
        return best;
    }
}
```

## 本地复核

Python 3 · 基础解 通过 2 + 45 组、Python 3 · 对照解 通过 2 + 46 组、Python 3 · 第三解 通过 2 + 45 组、C++ · 基础解 通过 2 + 9 组、C++ · 对照解 通过 2 + 9 组、Java · 基础解 通过 2 + 9 组、Java · 对照解 通过 2 + 9 组。

另用[手推例子](../examples.json)和边界输入逐版复核，这些检查单独统计。

本题另有 625 组输入用于[专项测试](../check_trees.py)。在 Hot 100 目录运行 `python3 -B check_trees.py --only 543` 可复测本题所有版本。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
