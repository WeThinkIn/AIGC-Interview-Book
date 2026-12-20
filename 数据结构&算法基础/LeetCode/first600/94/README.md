# 94. 二叉树的中序遍历

简单 · 算法 · [原题](https://leetcode.cn/problems/binary-tree-inorder-traversal/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../93/README.md) · [下一题](../95/README.md)

按左子树、根节点、右子树的顺序返回二叉树节点值。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/binary-tree-inorder-traversal/submissions/764028347/) | 71/71 | 0 ms | 100.00% | 19.1 MB | 46.91% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/binary-tree-inorder-traversal/submissions/764170933/) | 71/71 | 0 ms | 100.00% | 10.4 MB | 99.93% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/binary-tree-inorder-traversal/submissions/764170981/) | 71/71 | 0 ms | 100.00% | 42.4 MB | 85.65% |

</div>

## 用中序前驱的空右指针保存回程

当前节点没有左子树时直接访问。否则找左子树最右节点。第一次到达时借用它的空右指针指向当前节点，再进入左子树。沿这条临时边回来时删除它并访问根。

### 为什么成立

临时边只在原本为空的右指针上建立，第二次遇到同一前驱时必然已经走完左子树。每条原始边只被扫描常数次，所有临时边最终都会拆除。

时间复杂度为 `O(n)`，辅助空间为 `O(1) 不含输出`。

### 边界条件

遍历过程中树会暂时形成回路。若需要提前返回或并发读树，显式栈通常更合适。

### Python 3

```python
class Solution:
    def inorderTraversal(self, root):
        result = []
        node = root
        while node:
            if node.left is None:
                result.append(node.val)
                node = node.right
                continue
            prev = node.left
            while prev.right and prev.right is not node:
                prev = prev.right
            if prev.right is None:
                prev.right = node
                node = node.left
            else:
                prev.right = None
                result.append(node.val)
                node = node.right
        return result
```

## C++ 与 Java 的实现细节

Morris 遍历让左子树最右节点临时指回根，第二次遇到这条线索时先拆除再访问根。结束后恢复原树，时间 O(n)，不计输出空间 O(1)。

### C++

```cpp
class Solution {
public:
    vector<int> inorderTraversal(TreeNode* root) {
        vector<int> out;
        while (root != nullptr) {
            if (root->left == nullptr) {
                out.push_back(root->val);
                root = root->right;
            } else {
                TreeNode* p = root->left;
                while (p->right != nullptr && p->right != root) p = p->right;
                if (p->right == nullptr) {
                    p->right = root;
                    root = root->left;
                } else {
                    p->right = nullptr;
                    out.push_back(root->val);
                    root = root->right;
                }
            }
        }
        return out;
    }
};
```

### Java

```java
class Solution {
    public List<Integer> inorderTraversal(TreeNode root) {
        List<Integer> out = new ArrayList<>();
        while (root != null) {
            if (root.left == null) {
                out.add(root.val);
                root = root.right;
            } else {
                TreeNode p = root.left;
                while (p.right != null && p.right != root) p = p.right;
                if (p.right == null) {
                    p.right = root;
                    root = root.left;
                } else {
                    p.right = null;
                    out.add(root.val);
                    root = root.right;
                }
            }
        }
        return out;
    }
}
```

## 本地复核

Python 3 通过 4 + 45 组、C++ 通过 4 + 9 组、Java 通过 4 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
