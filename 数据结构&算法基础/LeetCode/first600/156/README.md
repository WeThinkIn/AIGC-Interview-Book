# 156. 上下翻转二叉树

中等 · 算法 · [原题](https://leetcode.cn/problems/binary-tree-upside-down/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../155/README.md) · [下一题](../157/README.md)

将二叉树沿最左路径上下翻转，原父节点变为新的右孩子，原右兄弟变为新的左孩子。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0100-0199/0156.Binary%20Tree%20Upside%20Down/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 沿左链保存父节点和原右兄弟

从根向下行走，先记住原左孩子，再把上一层保存的兄弟与父节点接到当前节点，最后向下移动一层。

### 为什么成立

每次处理一个新的左孩子时，它需要的两个新孩子正好是前一层保存的右兄弟和父节点。原右孩子都是叶子，不会有未处理的子树被覆盖。

时间复杂度为 `O(h)，h 为左链长度`，辅助空间为 `O(1)`。

### 边界条件

空树仍为空。原根没有父节点和兄弟，翻转后它的左右孩子都为空。

### Python 3

```python
class Solution:
    def upsideDownBinaryTree(self, root):
        parent = sibling = None
        while root:
            left = root.left
            root.left = sibling
            sibling = root.right
            root.right = parent
            parent = root
            root = left
        return parent
```

## C++ 与 Java 的实现细节

沿原树的左边界向下走，每次先保存下一个左孩子。上层的右孩子接成当前左孩子，上层本身接成当前右孩子。改变指针之前先保存旧链接。时间 O(h)，辅助空间 O(1)，原地翻转。

### C++

```cpp
class Solution {
public:
    TreeNode* upsideDownBinaryTree(TreeNode* root) {
        TreeNode* parent = nullptr;
        TreeNode* sibling = nullptr;
        while (root != nullptr) {
            TreeNode* next = root->left;
            root->left = sibling;
            sibling = root->right;
            root->right = parent;
            parent = root;
            root = next;
        }
        return parent;
    }
};
```

### Java

```java
class Solution {
    public TreeNode upsideDownBinaryTree(TreeNode root) {
        TreeNode parent = null;
        TreeNode sibling = null;
        while (root != null) {
            TreeNode next = root.left;
            root.left = sibling;
            sibling = root.right;
            root.right = parent;
            parent = root;
            root = next;
        }
        return parent;
    }
}
```

## 本地复核

Python 3 通过 3 项断言、C++ 通过 0 + 3 组、Java 通过 0 + 3 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
