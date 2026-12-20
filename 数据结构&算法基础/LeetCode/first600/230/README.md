# 230. 二叉搜索树中第 K 小的元素

中等 · 算法 · [原题](https://leetcode.cn/problems/kth-smallest-element-in-a-bst/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../229/README.md) · [下一题](../231/README.md)

在二叉搜索树中找按值升序的第 k 个节点，k 从 1 开始。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/kth-smallest-element-in-a-bst/submissions/764028712/) | 94/94 | 0 ms | 100.00% | 22.2 MB | 11.13% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 中序访问第 k 次立即停止

压入整条左链，每弹出一个节点就将 k 减一。第一次减到零时返回节点值，尚未访问的右侧部分无需继续遍历。

### 为什么成立

中序遍历恰好按升序弹出节点。停止时已经弹出 k 个节点，尚留在栈里的节点数至多为 h，所以所有压栈和出栈操作合计为 O(h+k)。

时间复杂度为 `O(h+k)`，辅助空间为 `O(h)`。

### 边界条件

树可能退化成链，h 不一定是对数级。若需频繁查询，可以为每个节点额外维护子树大小。

### Python 3

```python
class Solution:
    def kthSmallest(self, root, k: int):
        stack = []
        while stack or root:
            while root:
                stack.append(root)
                root = root.left
            root = stack.pop()
            k -= 1
            if not k:
                return root.val
            root = root.right
```

## C++ 与 Java 的实现细节

二叉搜索树的中序遍历按值递增，弹出第 k 个节点即可提前返回。时间 O(h+k)，栈空间 O(h)。

### C++

```cpp
class Solution {
public:
    int kthSmallest(TreeNode* root, int k) {
        vector<TreeNode*> stack;
        while (root || !stack.empty()) {
            while (root) {
                stack.push_back(root);
                root = root->left;
            }
            root = stack.back();
            stack.pop_back();
            if (--k == 0) return root->val;
            root = root->right;
        }
        return 0;
    }
};
```

### Java

```java
class Solution {
    public int kthSmallest(TreeNode root, int k) {
        Deque<TreeNode> path = new ArrayDeque<>();
        while (root != null || !path.isEmpty()) {
            while (root != null) {
                path.push(root);
                root = root.left;
            }
            root = path.pop();
            if (--k == 0)
                return root.val;
            root = root.right;
        }
        throw new IllegalArgumentException();
    }
}
```

## 本地复核

Python 3 通过 2 + 45 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
