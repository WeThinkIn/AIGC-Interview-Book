# 144. 二叉树的前序遍历

简单 · 算法 · [原题](https://leetcode.cn/problems/binary-tree-preorder-traversal/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../143/README.md) · [下一题](../145/README.md)

按根、左、右的次序返回二叉树节点值。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/binary-tree-preorder-traversal/submissions/764038198/) | 71/71 | 0 ms | 100.00% | 19 MB | 86.11% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 栈中先放右孩子

每次取出一个节点立即写入答案，把右孩子先压栈，左孩子后压栈。

### 为什么成立

后进先出让左孩子及其所有后代先于右孩子出栈，正好复现递归先序遍历。

时间复杂度为 `O(n)`，辅助空间为 `O(h)，h 为树高`。

### 边界条件

空树直接返回空列表。压栈次序和希望访问的次序相反。

### Python 3

```python
class Solution:
    def preorderTraversal(self, root):
        if not root:
            return []
        stack, ans = [root], []
        while stack:
            node = stack.pop()
            ans.append(node.val)
            if node.right:
                stack.append(node.right)
            if node.left:
                stack.append(node.left)
        return ans
```

## C++ 与 Java 的实现细节

前序要求先根再左后右。弹出节点时直接访问，先压右孩子再压左孩子，使左孩子最先弹出。时间 O(n)，辅助空间 O(h)。

### C++

```cpp
class Solution {
public:
    vector<int> preorderTraversal(TreeNode* root) {
        vector<int> out;
        vector<TreeNode*> st;
        if (root) st.push_back(root);
        while (!st.empty()) {
            auto p = st.back();
            st.pop_back();
            out.push_back(p->val);
            if (p->right) st.push_back(p->right);
            if (p->left) st.push_back(p->left);
        }
        return out;
    }
};
```

### Java

```java
class Solution {
    public List<Integer> preorderTraversal(TreeNode root) {
        List<Integer> out = new ArrayList<>();
        Deque<TreeNode> stack = new ArrayDeque<>();
        if (root != null)
            stack.push(root);
        while (!stack.isEmpty()) {
            TreeNode p = stack.pop();
            out.add(p.val);
            if (p.right != null)
                stack.push(p.right);
            if (p.left != null)
                stack.push(p.left);
        }
        return out;
    }
}
```

## 本地复核

Python 3 通过 4 + 101 组、C++ 通过 4 + 9 组、Java 通过 4 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
