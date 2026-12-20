# 110. 平衡二叉树

简单 · 算法 · [原题](https://leetcode.cn/problems/balanced-binary-tree/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../109/README.md) · [下一题](../111/README.md)

判断每棵子树左右高度之差是否都不超过一。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/balanced-binary-tree/submissions/764036780/) | 228/228 | 4 ms | 30.95% | 20.4 MB | 14.08% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/balanced-binary-tree/submissions/764041477/) | 228/228 | 0 ms | 100.00% | 20 MB | 74.73% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 后序遍历逐个检查左右高度差

显式后序栈先求出子树高度。父节点在两个孩子都处理完后取出高度，一旦差值超出一就立即结束。

### 为什么成立

节点平衡当且仅当左右子树都平衡且两边高度差不超过一。后序次序保证检查父节点时两个子树都已经通过。

时间复杂度为 `O(n)`，辅助空间为 `O(h)`。

### 边界条件

父节点使用完孩子的高度即可丢弃，保存中的高度只对应当前路径沿途待合并的子树。h 表示树高。

### Python 3 · 基础解

```python
class Solution:
    def isBalanced(self, root):
        if not root:
            return True
        stack = [(root, False)]
        heights = {}
        while stack:
            node, done = stack.pop()
            if done:
                a = heights.pop(node.left, 0)
                b = heights.pop(node.right, 0)
                if abs(a - b) > 1:
                    return False
                heights[node] = 1 + max(a, b)
            else:
                stack.append((node, True))
                if node.right:
                    stack.append((node.right, False))
                if node.left:
                    stack.append((node.left, False))
        return True
```

## 用平衡树最少节点数限制递归深度

空树高度为零，正常子树返回高度，失败返回负一。受本题五千个节点的限制，遇到第十八层的非空节点就能直接判为不平衡。

平衡树达到高度 h 至少要有 N(h)=1+N(h−1)+N(h−2) 个节点，从 N(0)=0、N(1)=1 可推出 N(18)=6764。其余节点按后序检查两个孩子的高度即可。

时间为 O(n)，辅助空间为 O(min(h, 18))，h 为树高。高度上限来自本题的节点数约束。换成更大的树应重新计算上限，或使用主版的显式栈。

### Python 3 · 对照解

```python
class Solution:
    def isBalanced(self, root):
        def height(node, depth):
            if not node:
                return 0
            # A balanced tree of height 18 would need at least 6764 nodes.
            if depth == 18:
                return -1
            left = height(node.left, depth + 1)
            if left < 0:
                return -1
            right = height(node.right, depth + 1)
            if right < 0 or abs(left - right) > 1:
                return -1
            return 1 + (left if left > right else right)

        return height(root, 1) >= 0
```

## C++ 与 Java 的实现细节

高度函数用 −1 同时传递失衡信息。子树已经失衡时提前返回，省去对祖先的重复计算。时间 O(n)，栈空间 O(h)。

### C++

```cpp
class Solution {
    int depth(TreeNode* p) {
        if (p == nullptr) return 0;
        int a = depth(p->left);
        if (a < 0) return -1;
        int b = depth(p->right);
        if (b < 0 || abs(a - b) > 1) return -1;
        return 1 + max(a, b);
    }

public:
    bool isBalanced(TreeNode* root) { return depth(root) >= 0; }
};
```

### Java

```java
class Solution {
    int depth(TreeNode p) {
        if (p == null)
            return 0;
        int a = depth(p.left);
        if (a < 0)
            return -1;
        int b = depth(p.right);
        if (b < 0 || Math.abs(a - b) > 1)
            return -1;
        return 1 + Math.max(a, b);
    }
    public boolean isBalanced(TreeNode root) {
        return depth(root) >= 0;
    }
}
```

## 本地复核

基础解 通过 3 + 90 组、对照解 通过 3 + 90 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
