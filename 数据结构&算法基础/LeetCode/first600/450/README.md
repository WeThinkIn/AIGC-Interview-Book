# 450. 删除二叉搜索树中的节点

中等 · 算法 · [原题](https://leetcode.cn/problems/delete-node-in-a-bst/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../449/README.md) · [下一题](../451/README.md)

在二叉搜索树中删除指定值，并返回保持有序性质的根节点。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/delete-node-in-a-bst/submissions/764050024/) | 95/95 | 0 ms | 100.00% | 21.8 MB | 54.70% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用中序后继把双子树删除化为单子树删除

按大小定位目标并保存父节点。如果目标有左右两个孩子，先用右子树最小值替代，再转而删除那个后继节点。最终让父指针越过至多有一个孩子的节点。

### 为什么成立

中序后继大于左子树全部值，且小于右子树其余值，替换后仍有序。它没有左孩子，可以直接用右孩子补位。

时间复杂度为 `O(h)，h 为树高`，辅助空间为 `O(1)`。

### 边界条件

用哨兵的右指针指向原根，便可统一处理删除根节点。目标不存在时保持原树。

### Python 3

```python
class Solution:
    def deleteNode(self, root, key):
        dummy = TreeNode(0)
        dummy.right = root
        parent, node = dummy, root
        while node and node.val != key:
            parent = node
            node = node.left if key < node.val else node.right
        if not node:
            return root
        if node.left and node.right:
            p, rep = node, node.right
            while rep.left:
                p, rep = rep, rep.left
            node.val = rep.val
            parent, node = p, rep
        child = node.left or node.right
        if parent.left is node:
            parent.left = child
        else:
            parent.right = child
        return dummy.right
```

## C++ 与 Java 的实现细节

先定位目标和父节点。若有两个孩子，用右子树最小键替换目标，再处理这个至多只有右孩子的后继节点。重新连接父节点指针即可。时间 O(h)，辅助空间 O(1)。

### C++

```cpp
class Solution {
public:
    TreeNode* deleteNode(TreeNode* root, int key) {
        TreeNode* prev = nullptr;
        TreeNode* p = root;
        while (p != nullptr && p->val != key) {
            prev = p;
            p = key < p->val ? p->left : p->right;
        }
        if (p == nullptr) return root;
        if (p->left != nullptr && p->right != nullptr) {
            TreeNode* target = p;
            prev = p;
            p = p->right;
            while (p->left != nullptr) {
                prev = p;
                p = p->left;
            }
            target->val = p->val;
        }
        TreeNode* child = p->left != nullptr ? p->left : p->right;
        if (prev == nullptr) return child;
        if (prev->left == p)
            prev->left = child;
        else
            prev->right = child;
        return root;
    }
};
```

### Java

```java
class Solution {
    public TreeNode deleteNode(TreeNode root, int key) {
        TreeNode prev = null;
        TreeNode p = root;
        while (p != null && p.val != key) {
            prev = p;
            p = key < p.val ? p.left : p.right;
        }
        if (p == null) return root;
        if (p.left != null && p.right != null) {
            TreeNode target = p;
            prev = p;
            p = p.right;
            while (p.left != null) {
                prev = p;
                p = p.left;
            }
            target.val = p.val;
        }
        TreeNode child = p.left != null ? p.left : p.right;
        if (prev == null) return child;
        if (prev.left == p)
            prev.left = child;
        else
            prev.right = child;
        return root;
    }
}
```

## 本地复核

Python 3 通过 3 + 65 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
