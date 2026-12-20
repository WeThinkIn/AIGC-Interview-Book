# 105. 从前序与中序遍历序列构造二叉树

中等 · 算法 · [原题](https://leetcode.cn/problems/construct-binary-tree-from-preorder-and-inorder-traversal/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../104/README.md) · [下一题](../106/README.md)

根据前序和中序遍历重建二叉树，题目保证值互不重复且两序列相容。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/construct-binary-tree-from-preorder-and-inorder-traversal/submissions/764028877/) | 203/203 | 2 ms | 90.52% | 20.1 MB | 98.81% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/construct-binary-tree-from-preorder-and-inorder-traversal/submissions/764171326/) | 203/203 | 0 ms | 100.00% | 26.2 MB | 99.81% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/construct-binary-tree-from-preorder-and-inorder-traversal/submissions/764171375/) | 203/203 | 2 ms | 99.11% | 44.7 MB | 91.96% |

</div>

## 用中序游标判断何时从左子树返回

前序依次创建节点，栈记录尚未匹配中序位置的祖先。栈顶若不等于中序当前值，下个前序节点属于它的左侧。若相等，连续弹出已完成左子树的祖先，再把新节点接到最后弹出的祖先右侧。

### 为什么成立

中序访问根之前必须完成左子树，因而游标首次指向栈顶值就标志着该节点的左侧已经结束。每个节点只压栈一次且最多弹出一次。

时间复杂度为 `O(n)`，辅助空间为 `O(h) 不含输出`。

### 边界条件

重复值会使游标无法唯一识别祖先。对于单链形状，用迭代重建可以避免 Python 递归深度限制。

### Python 3

```python
class Solution:
    def buildTree(self, preorder, inorder):
        if not preorder:
            return None
        root = TreeNode(preorder[0])
        stack = [root]
        pos = 0
        for i in range(1, len(preorder)):
            node = TreeNode(preorder[i])
            if stack[-1].val != inorder[pos]:
                stack[-1].left = node
            else:
                while stack and stack[-1].val == inorder[pos]:
                    parent = stack.pop()
                    pos += 1
                parent.right = node
            stack.append(node)
        return root
```

## C++ 与 Java 的实现细节

按前序创建节点。当栈顶与当前中序值相等时，连续弹出已经处理完左侧的祖先，下个节点应接到最后弹出的祖先右侧。时间 O(n)，辅助空间 O(h)。

### C++

```cpp
class Solution {
public:
    TreeNode* buildTree(vector<int>& preorder, vector<int>& inorder) {
        if (preorder.empty()) return nullptr;
        auto root = new TreeNode(preorder[0]);
        vector<TreeNode*> stack{root};
        int j = 0;
        for (int i = 1; i < preorder.size(); i++) {
            auto parent = stack.back();
            auto child = new TreeNode(preorder[i]);
            if (parent->val != inorder[j])
                parent->left = child;
            else {
                while (!stack.empty() && stack.back()->val == inorder[j]) {
                    parent = stack.back();
                    stack.pop_back();
                    j++;
                }
                parent->right = child;
            }
            stack.push_back(child);
        }
        return root;
    }
};
```

### Java

```java
class Solution {
    public TreeNode buildTree(int[] preorder, int[] inorder) {
        if (preorder.length == 0)
            return null;
        TreeNode root = new TreeNode(preorder[0]);
        Deque<TreeNode> stack = new ArrayDeque<>();
        stack.push(root);
        int j = 0;
        for (int i = 1; i < preorder.length; i++) {
            TreeNode parent = stack.peek(), child = new TreeNode(preorder[i]);
            if (parent.val != inorder[j])
                parent.left = child;
            else {
                while (!stack.isEmpty() && stack.peek().val == inorder[j]) {
                    parent = stack.pop();
                    j++;
                }
                parent.right = child;
            }
            stack.push(child);
        }
        return root;
    }
}
```

## 本地复核

Python 3 通过 2 + 45 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
