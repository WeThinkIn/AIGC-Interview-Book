# 104. 二叉树的最大深度

简单 · 算法 · [原题](https://leetcode.cn/problems/maximum-depth-of-binary-tree/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../103/README.md) · [下一题](../105/README.md)

求二叉树从根节点到最远叶节点路径上的节点个数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/maximum-depth-of-binary-tree/submissions/764028400/) | 40/40 | 0 ms | 100.00% | 21.7 MB | 94.39% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/maximum-depth-of-binary-tree/submissions/764171236/) | 40/40 | 0 ms | 100.00% | 21.5 MB | 98.12% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/maximum-depth-of-binary-tree/submissions/764171285/) | 40/40 | 3 ms | 8.71% | 46.3 MB | 53.60% |

</div>

## 在显式栈里携带深度

把根及深度 1 入栈。每次取出一个节点，更新最大深度，再把非空孩子和父深度加一压入栈。

### 为什么成立

每个节点只有一条从根到它的路径，入栈深度因此等于真实深度。遍历所有节点后，最大值一定落在最深叶节点上。h 表示树高。

时间复杂度为 `O(n)`，辅助空间为 `O(h)`。

### 边界条件

空树深度为零，单节点树为一。显式栈能处理远超过默认递归深度的单链树。

### Python 3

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

## C++ 与 Java 的实现细节

C++ 用显式栈携带深度，空间 O(h)。Java 按层出队统计层数，空间 O(w)。两种实现都在 O(n) 时间内遍历每个节点一次，避免深树递归。

### C++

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

### Java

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

## 本地复核

Python 3 通过 2 + 45 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
