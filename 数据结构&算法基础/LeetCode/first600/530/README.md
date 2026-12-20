# 530. 二叉搜索树的最小绝对差

简单 · 算法 · [原题](https://leetcode.cn/problems/minimum-absolute-difference-in-bst/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../529/README.md) · [下一题](../531/README.md)

求二叉搜索树中两个不同节点值之间的最小绝对差。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/minimum-absolute-difference-in-bst/submissions/764053983/) | 190/190 | 1 ms | 74.86% | 20.6 MB | 83.24% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 在中序序列上比较邻项

显式栈中序遍历，只保存刚刚访问的值和目前最小的间距。

### 为什么成立

中序结果按值递增。跨过若干项的差等于沿途各相邻差的总和，不会比其中最小的相邻差更小。

时间复杂度为 `O(n)`，辅助空间为 `O(h)，h 为树高`。

### 边界条件

题目保证至少有两个节点，第一次比较用负无穷哨兵，不产生有效候选。

### Python 3

```python
class Solution:
    def getMinimumDifference(self, root):
        stack = []
        previous = float("-inf")
        best = float("inf")
        while stack or root:
            while root:
                stack.append(root)
                root = root.left
            root = stack.pop()
            best = min(best, root.val - previous)
            previous = root.val
            root = root.right
        return best
```

## C++ 与 Java 的实现细节

搜索树中序遍历有序，最小差值一定发生在相邻元素间。Morris 遍历暂借前驱的空右指针返回父节点，回访时恢复原树。时间 O(n)，辅助空间 O(1)。

### C++

```cpp
class Solution {
public:
    int getMinimumDifference(TreeNode* root) {
        int prev = 0, best = INT_MAX;
        bool first = true;
        while (root != nullptr) {
            if (root->left != nullptr) {
                TreeNode* p = root->left;
                while (p->right != nullptr && p->right != root)
                    p = p->right;
                if (p->right == nullptr) {
                    p->right = root;
                    root = root->left;
                    continue;
                }
                p->right = nullptr;
            }
            if (!first) best = min(best, root->val - prev);
            prev = root->val;
            first = false;
            root = root->right;
        }
        return best;
    }
};
```

### Java

```java
class Solution {
    public int getMinimumDifference(TreeNode root) {
        int prev = 0, best = Integer.MAX_VALUE;
        boolean first = true;
        while (root != null) {
            if (root.left != null) {
                TreeNode p = root.left;
                while (p.right != null && p.right != root)
                    p = p.right;
                if (p.right == null) {
                    p.right = root;
                    root = root.left;
                    continue;
                }
                p.right = null;
            }
            if (!first) best = Math.min(best, root.val - prev);
            prev = root.val;
            first = false;
            root = root.right;
        }
        return best;
    }
}
```

## 本地复核

Python 3 通过 2 + 50 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
