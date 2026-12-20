# 404. 左叶子之和

简单 · 算法 · [原题](https://leetcode.cn/problems/sum-of-left-leaves/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../403/README.md) · [下一题](../405/README.md)

求一棵二叉树中所有作为左孩子的叶节点值之和。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/sum-of-left-leaves/submissions/764047994/) | 100/100 | 0 ms | 100.00% | 19.2 MB | 79.74% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 从父节点识别左叶子

深度优先遍历时先检查当前节点的左孩子，若它没有任何孩子就累加，否则将它压栈继续遍历。右子树也照常进入。

### 为什么成立

每个非根节点只有一个父节点。仅在检查父节点的左指针时计数，恰好覆盖每一个左叶子且不会重复。

时间复杂度为 `O(n)`，辅助空间为 `O(h)，h 为树高`。

### 边界条件

单节点树的根没有父节点，不计入答案。右子树内部也可能含有左叶子。

### Python 3

```python
class Solution:
    def sumOfLeftLeaves(self, root):
        if not root:
            return 0
        stack = [root]
        total = 0
        while stack:
            node = stack.pop()
            if node.left:
                child = node.left
                if not child.left and not child.right:
                    total += child.val
                else:
                    stack.append(child)
            if node.right:
                stack.append(node.right)
        return total
```

## C++ 与 Java 的实现细节

在父节点处判断左孩子是否为叶子，右子树只参与继续搜索。根节点单独成树时不会误计。时间 O(n)，递归栈 O(h)。

### C++

```cpp
class Solution {
public:
    int sumOfLeftLeaves(TreeNode* root) {
        if (root == nullptr) return 0;
        TreeNode* p = root->left;
        int left =
            p != nullptr && p->left == nullptr && p->right == nullptr ? p->val : sumOfLeftLeaves(p);
        return left + sumOfLeftLeaves(root->right);
    }
};
```

### Java

```java
class Solution {
    public int sumOfLeftLeaves(TreeNode root) {
        if (root == null) return 0;
        TreeNode p = root.left;
        int left = p != null && p.left == null && p.right == null ? p.val : sumOfLeftLeaves(p);
        return left + sumOfLeftLeaves(root.right);
    }
}
```

## 本地复核

Python 3 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
