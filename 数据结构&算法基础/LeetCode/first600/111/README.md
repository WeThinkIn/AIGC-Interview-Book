# 111. 二叉树的最小深度

简单 · 算法 · [原题](https://leetcode.cn/problems/minimum-depth-of-binary-tree/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../110/README.md) · [下一题](../112/README.md)

返回从根节点到最近叶节点的节点数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/minimum-depth-of-binary-tree/submissions/764036833/) | 53/53 | 1 ms | 84.94% | 43.3 MB | 97.97% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 在层序遍历中遇叶即停

让所有同深度的节点共用一个深度值。检查到首个没有孩子的节点就返回该值。

### 为什么成立

层序遍历按深度递增，若更浅处存在叶节点，搜索早已终止。

时间复杂度为 `O(n)`，辅助空间为 `O(w)，w 为最大层宽`。

### 边界条件

只有一个孩子的节点仍须向下走。空树的深度为零。

### Python 3

```python
class Solution:
    def minDepth(self, root):
        if not root:
            return 0
        level, depth = [root], 1
        while level:
            following = []
            for node in level:
                if node.left is None and node.right is None:
                    return depth
                if node.left:
                    following.append(node.left)
                if node.right:
                    following.append(node.right)
            level = following
            depth += 1
```

## C++ 与 Java 的实现细节

广度优先遍历遇到的第一个叶子深度最小。只有左右孩子同时为空才能提前结束，单支树也不会把缺少的孩子算作叶子。最坏时间 O(n)，空间 O(w)。

### C++

```cpp
class Solution {
public:
    int minDepth(TreeNode* root) {
        if (!root) return 0;
        queue<TreeNode*> q;
        q.push(root);
        int depth = 0;
        while (!q.empty()) {
            depth++;
            for (int count = q.size(); count > 0; count--) {
                auto p = q.front();
                q.pop();
                if (!p->left && !p->right) return depth;
                if (p->left) q.push(p->left);
                if (p->right) q.push(p->right);
            }
        }
        return depth;
    }
};
```

### Java

```java
class Solution {
    public int minDepth(TreeNode root) {
        if (root == null)
            return 0;
        Deque<TreeNode> q = new ArrayDeque<>();
        q.add(root);
        int depth = 0;
        while (!q.isEmpty()) {
            depth++;
            for (int count = q.size(); count > 0; count--) {
                TreeNode p = q.remove();
                if (p.left == null && p.right == null)
                    return depth;
                if (p.left != null)
                    q.add(p.left);
                if (p.right != null)
                    q.add(p.right);
            }
        }
        return depth;
    }
}
```

## 本地复核

Python 3 通过 2 + 101 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
