# 543. 二叉树的直径

简单 · 算法 · [原题](https://leetcode.cn/problems/diameter-of-binary-tree/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../542/README.md) · [下一题](../544/README.md)

求树中任意两节点间最长简单路径所包含的边数。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/diameter-of-binary-tree/submissions/764028534/) | 106/106 | 4 ms | 55.69% | 21.8 MB | 67.27% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/diameter-of-binary-tree/submissions/764032726/) | 106/106 | 3 ms | 87.61% | 21.4 MB | 99.98% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 后序合并两条向下的最长链

后序遍历时保留孩子的子树高度。在当前节点，左高加右高是经过它的最长路径边数，向父节点只能上交一侧较高的高度加一。

### 为什么成立

每条简单路径都有唯一的最高节点，两端分别位于该节点两侧或有一端就是它自身。遍历所有最高节点即可覆盖最优路径。合并后删除两个孩子的高度记录，只保留仍需使用的结果。

时间复杂度为 `O(n)`，辅助空间为 `O(h)`。

### 边界条件

路径不一定经过根。高度按节点数记录，而直径按边数记录，单节点树的答案是零。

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

## C++ 与 Java 的实现细节

向上返回从当前节点向下的最大节点数，两侧高度相加正好是经过当前节点的最长路径边数。遍历中更新最大值，时间 O(n)，栈空间 O(h)。

### C++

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

### Java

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

## 本地复核

基础解 通过 2 + 45 组、对照解 通过 2 + 46 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
