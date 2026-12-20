# 337. 打家劫舍 III

中等 · 算法 · [原题](https://leetcode.cn/problems/house-robber-iii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../336/README.md) · [下一题](../338/README.md)

二叉树中不能同时选择直接相连的节点，求可选节点值之和的最大值。

Python 3 推荐先看[基础解](main.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/house-robber-iii/submissions/764045165/) | 124/124 | 4 ms | 36.04% | 20.5 MB | 74.59% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/house-robber-iii/submissions/764146165/) | 124/124 | 4 ms | 35.93% | 21.7 MB | 12.28% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 后序合并选择与跳过两种收益

用显式栈执行后序遍历。每棵子树返回跳过根和选择根两种最大收益，先算完左右子树再合并。

### 为什么成立

选择根时两个孩子都必须跳过，收益为根值加两侧跳过状态。跳过根时左右子树互不限制，可各取两个状态的最大值。

时间复杂度为 `O(n)`，辅助空间为 `O(h)，h 为树高`。

### 边界条件

空子树的两种收益都为零。每次合并弹出已完成的孩子结果，避免为整棵树保存状态。

### Python 3 · 基础解

```python
class Solution:
    def rob(self, root):
        if not root:
            return 0
        stack = [(root, False)]
        values = []
        while stack:
            node, seen = stack.pop()
            if not node:
                values.append((0, 0))
            elif seen:
                ra, rb = values.pop()
                la, lb = values.pop()
                values.append((max(la, lb) + max(ra, rb), node.val + la + ra))
            else:
                stack.append((node, True))
                stack.append((node.right, False))
                stack.append((node.left, False))
        return max(values[0])
```

## 反向遍历层序数组计算两种选取状态

将节点按层写入数组并倒序求解。每个节点保存不选自身的最大值，以及不限选法的最大值。

不选当前节点时左右子树都能自由取最优值。选当前节点时，左右孩子必须跳过。倒序遍历保证这四个子状态均已求出。

时间为 O(n)，辅助空间为 O(n)。显式存储整棵树的状态可以省去反复压入访问标记。单支长链也不依赖递归栈。

### Python 3 · 对照解

```python
class Solution:
    def rob(self, root):
        order = [root]
        for node in order:
            if node.left:
                order.append(node.left)
            if node.right:
                order.append(node.right)
        dp = {None: (0, 0)}
        for node in reversed(order):
            a, b = dp[node.left]
            c, d = dp[node.right]
            skip = b + d
            dp[node] = (skip, max(skip, node.val + a + c))
        return dp[root][1]
```

## C++ 与 Java 的实现细节

后序遍历为每棵子树计算不选根、选根两个收益。不选时左右子树独立取最大值，选根时两个孩子都必须跳过。时间 O(n)，递归栈 O(h)。

### C++

```cpp
class Solution {
public:
    int rob(TreeNode* root) {
        auto dfs = [&](auto&& self, TreeNode* p) -> pair<int, int> {
            if (!p) return {0, 0};
            auto [l0, l1] = self(self, p->left);
            auto [r0, r1] = self(self, p->right);
            return {max(l0, l1) + max(r0, r1), p->val + l0 + r0};
        };
        auto [skip, take] = dfs(dfs, root);
        return max(skip, take);
    }
};
```

### Java

```java
class Solution {
    private int[] dfs(TreeNode node) {
        if (node == null) return new int[2];
        int[] l = dfs(node.left), r = dfs(node.right);
        return new int[] {Math.max(l[0], l[1]) + Math.max(r[0], r[1]), node.val + l[0] + r[0]};
    }
    public int rob(TreeNode root) {
        int[] res = dfs(root);
        return Math.max(res[0], res[1]);
    }
}
```

## 本地复核

基础解 通过 2 + 75 组、对照解 通过 2 + 75 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
