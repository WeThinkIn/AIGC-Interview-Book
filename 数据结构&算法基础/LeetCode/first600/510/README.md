# 510. 二叉搜索树中的中序后继 II

中等 · 算法 · [原题](https://leetcode.cn/problems/inorder-successor-in-bst-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../509/README.md) · [下一题](../511/README.md)

从给定搜索树节点出发，找到中序遍历中紧随它的节点。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0500-0599/0510.Inorder%20Successor%20in%20BST%20II/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 沿父指针定位中序后继

有右子树时走到其中最左端。否则沿父指针上行，跳过从右侧回来的祖先。

### 为什么成立

右子树最左端是所有右侧后代中最小者。若没有右子树，首次从左侧回到的祖先恰好尚未被访问。

时间复杂度为 `O(h)，h 为树高`，辅助空间为 `O(1)`。

### 边界条件

不必访问节点值。一直沿右边回到根说明当前节点最大，后继为空。

### Python 3

```python
class Solution:
    def inorderSuccessor(self, node):
        if node.right:
            node = node.right
            while node.left:
                node = node.left
            return node
        while node.parent and node is node.parent.right:
            node = node.parent
        return node.parent
```

## C++ 与 Java 的实现细节

存在右子树时，后继是右子树的最左节点。否则沿父指针上行，第一次由左孩子走向父节点时就找到了后继。全程只比较节点身份，时间 O(h)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    Node* inorderSuccessor(Node* node) {
        if (node->right != nullptr) {
            node = node->right;
            while (node->left != nullptr)
                node = node->left;
            return node;
        }
        while (node->parent != nullptr && node->parent->right == node)
            node = node->parent;
        return node->parent;
    }
};
```

### Java

```java
class Solution {
    public Node inorderSuccessor(Node node) {
        if (node.right != null) {
            node = node.right;
            while (node.left != null)
                node = node.left;
            return node;
        }
        while (node.parent != null && node.parent.right == node)
            node = node.parent;
        return node.parent;
    }
}
```

## 本地复核

Python 3 通过 630 项断言、C++ 通过 0 + 15 组、Java 通过 0 + 15 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
