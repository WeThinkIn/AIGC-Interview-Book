# 235. 二叉搜索树的最近公共祖先

中等 · 算法 · [原题](https://leetcode.cn/problems/lowest-common-ancestor-of-a-binary-search-tree/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../234/README.md) · [下一题](../236/README.md)

寻找二叉搜索树中两个指定节点的最近公共祖先。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/lowest-common-ancestor-of-a-binary-search-tree/submissions/764040005/) | 31/31 | 69 ms | 72.10% | 21.5 MB | 93.00% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 沿搜索树找到两条查找路径的分界点

先确定两个目标值的较小者和较大者。如果根值在区间左侧，两个目标都在右子树。根值在区间右侧则都在左子树。否则直接返回根。

### 为什么成立

在两条查找路径仍同行时，更深的共同祖先必在同一侧。第一次遇到路径分开或某条路径终止的节点，它已经是最深的共同节点。h 为树高。

时间复杂度为 `O(h)`，辅助空间为 `O(1)`。

### 边界条件

祖先可以是目标节点自身，所以边界等于目标值时也必须返回当前节点。

### Python 3

```python
class Solution:
    def lowestCommonAncestor(self, root, p, q):
        lo, hi = sorted((p.val, q.val))
        while root:
            if root.val < lo:
                root = root.right
            elif root.val > hi:
                root = root.left
            else:
                return root
```

## C++ 与 Java 的实现细节

二叉搜索树中若目标值同时小于当前值就向左，同时大于就向右。第一次分居两侧或命中目标时，当前节点就是最近公共祖先。时间 O(h)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    TreeNode* lowestCommonAncestor(TreeNode* root, TreeNode* p, TreeNode* q) {
        while (root != nullptr) {
            if (root->val > p->val && root->val > q->val)
                root = root->left;
            else if (root->val < p->val && root->val < q->val)
                root = root->right;
            else
                break;
        }
        return root;
    }
};
```

### Java

```java
class Solution {
    public TreeNode lowestCommonAncestor(TreeNode root, TreeNode p, TreeNode q) {
        while (root != null) {
            if (root.val > p.val && root.val > q.val)
                root = root.left;
            else if (root.val < p.val && root.val < q.val)
                root = root.right;
            else
                break;
        }
        return root;
    }
}
```

## 本地复核

Python 3 通过 3 + 64 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
