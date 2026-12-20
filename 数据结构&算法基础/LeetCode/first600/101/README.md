# 101. 对称二叉树

简单 · 算法 · [原题](https://leetcode.cn/problems/symmetric-tree/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../100/README.md) · [下一题](../102/README.md)

判断一棵二叉树能否沿根节点的中轴镜像重合。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/symmetric-tree/submissions/764028486/) | 201/201 | 0 ms | 100.00% | 19.1 MB | 85.94% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/symmetric-tree/submissions/764171133/) | 201/201 | 0 ms | 100.00% | 18.1 MB | 64.05% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/symmetric-tree/submissions/764171183/) | 201/201 | 0 ms | 100.00% | 43.1 MB | 19.67% |

</div>

## 成对比较镜像位置

用栈保存需要互为镜像的节点对。两者都为空可以继续，只有一个为空就失败。值相同的非空节点再拆成外侧一对和内侧一对。

### 为什么成立

两棵非空子树互为镜像，当且仅当根值相同且两对交叉子树分别互为镜像。逐层检查正好覆盖这些必要且充分的条件。

时间复杂度为 `O(n)`，辅助空间为 `O(h)`。

### 边界条件

只检查每层的值是否回文，会忽略空孩子方向。两个值相同的右孩子未必互为镜像。

### Python 3

```python
class Solution:
    def isSymmetric(self, root):
        stack = [(root.left, root.right)] if root else []
        while stack:
            a, b = stack.pop()
            if a is None or b is None:
                if a is not b:
                    return False
                continue
            if a.val != b.val:
                return False
            stack.append((a.left, b.right))
            stack.append((a.right, b.left))
        return True
```

## C++ 与 Java 的实现细节

成对访问左右对称的两个位置，先比较空值与键值，再交叉比较内、外两对子树。时间 O(n)，栈空间 O(h)。

### C++

```cpp
class Solution {
    bool mirror(TreeNode* a, TreeNode* b) {
        if (!a || !b) return a == b;
        return a->val == b->val && mirror(a->left, b->right) && mirror(a->right, b->left);
    }

public:
    bool isSymmetric(TreeNode* root) { return !root || mirror(root->left, root->right); }
};
```

### Java

```java
class Solution {
    private boolean mirror(TreeNode a, TreeNode b) {
        if (a == null || b == null)
            return a == b;
        return a.val == b.val && mirror(a.left, b.right) && mirror(a.right, b.left);
    }
    public boolean isSymmetric(TreeNode root) {
        return root == null || mirror(root.left, root.right);
    }
}
```

## 本地复核

Python 3 通过 2 + 45 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
