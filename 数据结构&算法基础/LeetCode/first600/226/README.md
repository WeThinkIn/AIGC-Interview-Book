# 226. 翻转二叉树

简单 · 算法 · [原题](https://leetcode.cn/problems/invert-binary-tree/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../225/README.md) · [下一题](../227/README.md)

原地把二叉树翻转成镜像，返回原根节点。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/invert-binary-tree/submissions/764028448/) | 77/77 | 0 ms | 100.00% | 19.2 MB | 20.36% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 逐个节点交换两棵子树

用栈遍历所有非空节点。弹出节点后把左右引用同时交换，再把两个孩子依次压栈。

### 为什么成立

一棵树的镜像由根、右子树的镜像和左子树的镜像组成。先交换根处两条边，再对子树做相同操作，归纳可知得到整树镜像。

时间复杂度为 `O(n)`，辅助空间为 `O(h)`。

### 边界条件

不要先赋值给左指针再从它读旧值。两次连续翻转应恢复每一条原始边。

### Python 3

```python
class Solution:
    def invertTree(self, root):
        stack = [root] if root else []
        while stack:
            node = stack.pop()
            node.left, node.right = node.right, node.left
            if node.left:
                stack.append(node.left)
            if node.right:
                stack.append(node.right)
        return root
```

## C++ 与 Java 的实现细节

先反转左右子树，再交换两侧引用。只需要保存已反转的左子树根，全部节点都在原树上重接。时间 O(n)，递归空间 O(h)。

### C++

```cpp
class Solution {
public:
    TreeNode* invertTree(TreeNode* root) {
        if (root == nullptr) return nullptr;
        TreeNode* left = invertTree(root->left);
        root->left = invertTree(root->right);
        root->right = left;
        return root;
    }
};
```

### Java

```java
class Solution {
    public TreeNode invertTree(TreeNode root) {
        if (root == null)
            return null;
        TreeNode left = invertTree(root.left);
        root.left = invertTree(root.right);
        root.right = left;
        return root;
    }
}
```

## 本地复核

Python 3 通过 3 + 45 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
