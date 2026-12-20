# 129. 求根节点到叶节点数字之和

中等 · 算法 · [原题](https://leetcode.cn/problems/sum-root-to-leaf-numbers/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../128/README.md) · [下一题](../130/README.md)

把每条从根到叶子的数字路径视作十进制数，求所有这些数之和。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/sum-root-to-leaf-numbers/submissions/764037653/) | 108/108 | 0 ms | 100.00% | 19 MB | 88.52% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 用十进制递推传递路径前缀

栈中同时保存节点和到其父亲的路径值。处理节点时用原值乘十再加当前数字。若它是叶子，就把完整路径数加入总和。

### 为什么成立

乘十正好为新数位留出位置。每个叶子对应唯一的根路径，所以各条路径恰好累加一次。

时间复杂度为 `O(n)`，辅助空间为 `O(h)`。

### 边界条件

单边节点仍有后续路径，不能提前计入。路径的前导零不改变数值。h 为树高。

### Python 3

```python
class Solution:
    def sumNumbers(self, root):
        if not root:
            return 0
        stack = [(root, 0)]
        total = 0
        while stack:
            node, value = stack.pop()
            value = value * 10 + node.val
            if node.left:
                stack.append((node.left, value))
            if node.right:
                stack.append((node.right, value))
            if not node.left and not node.right:
                total += value
        return total
```

## C++ 与 Java 的实现细节

沿路径逐位累积十进制值，遇到叶子才返回完整数字。空子树贡献零，避免单支节点重复计数。时间 O(n)，空间 O(h)。

### C++

```cpp
class Solution {
    int visit(TreeNode* p, int value) {
        if (p == nullptr) return 0;
        value = value * 10 + p->val;
        if (p->left == nullptr && p->right == nullptr) return value;
        return visit(p->left, value) + visit(p->right, value);
    }

public:
    int sumNumbers(TreeNode* root) { return visit(root, 0); }
};
```

### Java

```java
class Solution {
    int visit(TreeNode p, int value) {
        if (p == null)
            return 0;
        value = value * 10 + p.val;
        if (p.left == null && p.right == null)
            return value;
        return visit(p.left, value) + visit(p.right, value);
    }
    public int sumNumbers(TreeNode root) {
        return visit(root, 0);
    }
}
```

## 本地复核

Python 3 通过 2 + 90 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
