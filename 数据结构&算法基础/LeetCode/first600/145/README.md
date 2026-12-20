# 145. 二叉树的后序遍历

简单 · 算法 · [原题](https://leetcode.cn/problems/binary-tree-postorder-traversal/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../144/README.md) · [下一题](../146/README.md)

按左、右、根的次序返回二叉树节点值。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/binary-tree-postorder-traversal/submissions/764038265/) | 71/71 | 0 ms | 100.00% | 19.1 MB | 47.92% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 逆转根右左的访问序列

先用栈得到根、右、左次序的整段序列，再原地翻转结果。

### 为什么成立

翻转后最先出现的根会移到末尾，左右子树的先后关系也会对调。每棵子树内部同样满足这一关系，得到后序遍历。

时间复杂度为 `O(n)`，辅助空间为 `O(h)，h 为树高`。

### 边界条件

栈中先压左再压右。若直接翻转普通先序遍历，左右子树的顺序会相反。

### Python 3

```python
class Solution:
    def postorderTraversal(self, root):
        if not root:
            return []
        stack, ans = [root], []
        while stack:
            node = stack.pop()
            ans.append(node.val)
            if node.left:
                stack.append(node.left)
            if node.right:
                stack.append(node.right)
        ans.reverse()
        return ans
```

## C++ 与 Java 的实现细节

先按根、右、左的次序迭代遍历，再翻转整个结果得到左、右、根。时间 O(n)，辅助空间 O(h)。

### C++

```cpp
class Solution {
public:
    vector<int> postorderTraversal(TreeNode* root) {
        vector<int> out;
        vector<TreeNode*> st;
        if (root) st.push_back(root);
        while (!st.empty()) {
            auto p = st.back();
            st.pop_back();
            out.push_back(p->val);
            if (p->left) st.push_back(p->left);
            if (p->right) st.push_back(p->right);
        }
        reverse(out.begin(), out.end());
        return out;
    }
};
```

### Java

```java
class Solution {
    public List<Integer> postorderTraversal(TreeNode root) {
        List<Integer> out = new ArrayList<>();
        Deque<TreeNode> stack = new ArrayDeque<>();
        if (root != null)
            stack.push(root);
        while (!stack.isEmpty()) {
            TreeNode p = stack.pop();
            out.add(p.val);
            if (p.left != null)
                stack.push(p.left);
            if (p.right != null)
                stack.push(p.right);
        }
        Collections.reverse(out);
        return out;
    }
}
```

## 本地复核

Python 3 通过 4 + 101 组、C++ 通过 4 + 9 组、Java 通过 4 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
