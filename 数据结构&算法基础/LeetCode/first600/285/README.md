# 285. 二叉搜索树中的中序后继

中等 · 算法 · [原题](https://leetcode.cn/problems/inorder-successor-in-bst/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../284/README.md) · [下一题](../286/README.md)

返回二叉搜索树中给定节点的中序后继节点。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0200-0299/0285.Inorder%20Successor%20in%20BST/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 沿搜索路径寻找严格上界

遇到大于目标的节点就把它记作候选并去左侧寻找更小的值，否则转向右侧。

### 为什么成立

键值互异时中序后继就是大于目标的最小键。每次舍弃的子树要么全部不合格，要么全部不优于现有候选。

时间复杂度为 `O(h)`，辅助空间为 `O(1)`。

### 边界条件

若目标已经是最大节点则返回空。要返回原树中的对象。

### Python 3

```python
class Solution:
    def inorderSuccessor(self, root, p):
        best = None
        while root:
            if root.val > p.val:
                best = root
                root = root.left
            else:
                root = root.right
        return best
```

## C++ 与 Java 的实现细节

按严格大于目标值的条件做搜索。当前键更大时存为候选并往左，否则往右。如果一路没有更大键就返回空。时间 O(h)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    TreeNode* inorderSuccessor(TreeNode* root, TreeNode* p) {
        TreeNode* best = nullptr;
        while (root != nullptr) {
            if (root->val > p->val) {
                best = root;
                root = root->left;
            } else
                root = root->right;
        }
        return best;
    }
};
```

### Java

```java
class Solution {
    public TreeNode inorderSuccessor(TreeNode root, TreeNode p) {
        TreeNode best = null;
        while (root != null) {
            if (root.val > p.val) {
                best = root;
                root = root.left;
            } else
                root = root.right;
        }
        return best;
    }
}
```

## 本地复核

Python 3 通过 630 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
