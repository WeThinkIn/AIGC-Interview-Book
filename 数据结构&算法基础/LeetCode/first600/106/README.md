# 106. 从中序与后序遍历序列构造二叉树

中等 · 算法 · [原题](https://leetcode.cn/problems/construct-binary-tree-from-inorder-and-postorder-traversal/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../105/README.md) · [下一题](../107/README.md)

用节点值互不相同的中序和后序序列恢复二叉树。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/construct-binary-tree-from-inorder-and-postorder-traversal/submissions/764036593/) | 202/202 | 1 ms | 91.95% | 20 MB | 99.65% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 逆序后序遍历与中序游标

后序倒读依次进入根、右子树和左子树。栈顶尚未与逆序中序相遇时接右孩子，相遇时连续弹出已完成右侧的节点，把新节点接到最后弹出的节点左边。

### 为什么成立

逆序中序按右、根、左展开。弹出一个根说明其右侧已经完整，若上一层也立刻匹配，刚弹出的节点就没有左子树。首个还需展开的左子树位置由此唯一确定。

时间复杂度为 `O(n)`，辅助空间为 `O(h)，h 为树高`。

### 边界条件

中序游标只在弹栈时移动。显式栈可以处理退化成链的树。

### Python 3

```python
class Solution:
    def buildTree(self, inorder, postorder):
        if not postorder:
            return None
        root = TreeNode(postorder[-1])
        stack = [root]
        i = len(inorder) - 1
        for j in range(len(postorder) - 2, -1, -1):
            node = TreeNode(postorder[j])
            if stack[-1].val != inorder[i]:
                stack[-1].right = node
            else:
                while stack and stack[-1].val == inorder[i]:
                    parent = stack.pop()
                    i -= 1
                parent.left = node
            stack.append(node)
        return root
```

## C++ 与 Java 的实现细节

反向读取后序，按根、右、左的次序建树。反向中序表明何时已处理完右子树并应回到某个祖先的左侧。时间 O(n)，栈空间 O(h)。

### C++

```cpp
class Solution {
public:
    TreeNode* buildTree(vector<int>& inorder, vector<int>& postorder) {
        if (postorder.empty()) return nullptr;
        auto root = new TreeNode(postorder.back());
        vector<TreeNode*> path{root};
        int k = int(inorder.size()) - 1;
        for (int i = k - 1; i >= 0; i--) {
            auto p = path.back(), child = new TreeNode(postorder[i]);
            if (p->val != inorder[k])
                p->right = child;
            else {
                while (!path.empty() && path.back()->val == inorder[k]) {
                    p = path.back();
                    path.pop_back();
                    k--;
                }
                p->left = child;
            }
            path.push_back(child);
        }
        return root;
    }
};
```

### Java

```java
class Solution {
    public TreeNode buildTree(int[] inorder, int[] postorder) {
        int k = inorder.length - 1;
        if (k < 0)
            return null;
        TreeNode root = new TreeNode(postorder[k]);
        Deque<TreeNode> path = new ArrayDeque<>();
        path.push(root);
        for (int i = k - 1; i >= 0; i--) {
            TreeNode p = path.peek(), child = new TreeNode(postorder[i]);
            if (p.val != inorder[k])
                p.right = child;
            else {
                while (!path.isEmpty() && path.peek().val == inorder[k]) {
                    p = path.pop();
                    k--;
                }
                p.left = child;
            }
            path.push(child);
        }
        return root;
    }
}
```

## 本地复核

Python 3 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
