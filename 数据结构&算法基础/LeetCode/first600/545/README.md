# 545. 二叉树的边界

中等 · 算法 · [原题](https://leetcode.cn/problems/boundary-of-binary-tree/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../544/README.md) · [下一题](../546/README.md)

逆时针列出二叉树的根、左边界、所有叶子和反向右边界。

**会员题，仅完成本地验证。** 本题参考 [Doocs 公开题型说明](https://github.com/doocs/leetcode/blob/a53b868b7e9463b2e78f72ebf819c7c40c70c68b/solution/0500-0599/0545.Boundary%20of%20Binary%20Tree/README.md)（CC BY-SA 4.0）核对题意和接口。方法签名依据公开资料整理，仍需与会员编辑器的当前模板核对。源码及补充测试由本书另行实现。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](solution.py) | 会员题 · 仅本地 | — | — | — | — | — |
| [C++](solution.cpp) | 会员题 · 仅本地 | — | — | — | — | — |
| [Java](Solution.java) | 会员题 · 仅本地 | — | — | — | — | — |

</div>

## 左右轮廓与叶节点分段收集

左右两段分别从根的对应孩子出发，沿外侧优先的路径只收非叶节点。中间用先左后右的深度优先遍历收集叶子。

### 为什么成立

根、非叶轮廓和叶子互不重复，三段内部的访问方向分别符合边界定义。最后反转右轮廓就得到完整次序。

时间复杂度为 `O(n)`，辅助空间为 `O(h)，不计输出`。

### 边界条件

根仅有一侧孩子时不能从另一侧借道补边。单节点树只输出一次根。

### Python 3

```python
class Solution:
    def boundaryOfBinaryTree(self, root):
        if not root:
            return []
        out = [root.val]
        node = root.left
        while node and (node.left or node.right):
            out.append(node.val)
            node = node.left or node.right
        stack = [c for c in (root.right, root.left) if c]
        while stack:
            node = stack.pop()
            if not node.left and not node.right:
                out.append(node.val)
            if node.right:
                stack.append(node.right)
            if node.left:
                stack.append(node.left)
        right = []
        node = root.right
        while node and (node.left or node.right):
            right.append(node.val)
            node = node.right or node.left
        out.extend(reversed(right))
        return out
```

## C++ 与 Java 的实现细节

根节点只加一次。先沿左边界向下收集非叶节点，再用栈从左到右访问所有叶子，最后把右边界非叶节点倒序追加。缺少一侧孩子时边界沿另一侧继续。时间 O(n)，辅助空间 O(h)。

### C++

```cpp
class Solution {
public:
    vector<int> boundaryOfBinaryTree(TreeNode* root) {
        if (!root) return {};
        vector<int> out{root->val};
        if (!root->left && !root->right) return out;
        for (auto p = root->left; p; p = p->left ? p->left : p->right)
            if (p->left || p->right) out.push_back(p->val);
        vector<TreeNode*> st{root};
        while (!st.empty()) {
            auto p = st.back();
            st.pop_back();
            if (!p->left && !p->right) out.push_back(p->val);
            if (p->right) st.push_back(p->right);
            if (p->left) st.push_back(p->left);
        }
        int start = out.size();
        for (auto p = root->right; p; p = p->right ? p->right : p->left)
            if (p->left || p->right) out.push_back(p->val);
        reverse(out.begin() + start, out.end());
        return out;
    }
};
```

### Java

```java
class Solution {
    public List<Integer> boundaryOfBinaryTree(TreeNode root) {
        List<Integer> out = new ArrayList<>();
        if (root == null) return out;
        out.add(root.val);
        if (root.left == null && root.right == null) return out;
        for (TreeNode p = root.left; p != null; p = p.left != null ? p.left : p.right)
            if (p.left != null || p.right != null) out.add(p.val);
        Deque<TreeNode> st = new ArrayDeque<>();
        st.push(root);
        while (!st.isEmpty()) {
            TreeNode p = st.pop();
            if (p.left == null && p.right == null) out.add(p.val);
            if (p.right != null) st.push(p.right);
            if (p.left != null) st.push(p.left);
        }
        int start = out.size();
        for (TreeNode p = root.right; p != null; p = p.right != null ? p.right : p.left)
            if (p.left != null || p.right != null) out.add(p.val);
        Collections.reverse(out.subList(start, out.size()));
        return out;
    }
}
```

## 本地复核

Python 3 通过 3 项断言、C++ 通过 0 + 3 组、Java 通过 0 + 3 组。

会员题只用自拟用例，公开样例计为零。

[复现方法](../复现.md) · [本题证据](verification.json)
