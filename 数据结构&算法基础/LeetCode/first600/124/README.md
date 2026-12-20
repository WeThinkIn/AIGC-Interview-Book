# 124. 二叉树中的最大路径和

困难 · 算法 · [原题](https://leetcode.cn/problems/binary-tree-maximum-path-sum/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../123/README.md) · [下一题](../125/README.md)

求二叉树中任一非空简单路径的最大节点和，路径可从任意节点开始和结束。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/binary-tree-maximum-path-sum/submissions/764029037/) | 97/97 | 14 ms | 13.10% | 23.7 MB | 15.28% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/binary-tree-maximum-path-sum/submissions/764031745/) | 97/97 | 6 ms | 93.14% | 23.5 MB | 67.77% |
| [C++](solution.cpp) | [官网通过](https://leetcode.cn/problems/binary-tree-maximum-path-sum/submissions/764171866/) | 97/97 | 1 ms | 25.19% | 27.4 MB | 50.41% |
| [Java](Solution.java) | [官网通过](https://leetcode.cn/problems/binary-tree-maximum-path-sum/submissions/764171911/) | 97/97 | 1 ms | 99.22% | 46.2 MB | 5.01% |

</div>

## 全局路径可以分叉，向父节点只能延伸一边

后序计算每个孩子提供的最大单臂贡献。小于零的贡献可以丢弃。以当前节点为最高点时可同时取左右两臂，返回父节点时只能取较大的一臂。

### 为什么成立

路径经过父边后只能再接一条孩子边，否则会在当前节点形成三叉。每条完整路径都有唯一最高点，将所有节点处的双臂和取最大即可。

时间复杂度为 `O(n)`，辅助空间为 `O(h)`。

### 边界条件

全树为负时仍需选一个节点，因此全局初值取根的值。只能截断孩子贡献，不能允许空路径成为答案。

### Python 3 · 基础解

```python
class Solution:
    def maxPathSum(self, root):
        best = root.val
        gain = {}
        stack = [(root, False)]
        while stack:
            node, done = stack.pop()
            if not done:
                stack.append((node, True))
                if node.right:
                    stack.append((node.right, False))
                if node.left:
                    stack.append((node.left, False))
                continue
            left = max(0, gain.pop(node.left, 0))
            right = max(0, gain.pop(node.right, 0))
            best = max(best, node.val + left + right)
            gain[node] = node.val + max(left, right)
        return best
```

## 逆序遍历并用栈保存分支贡献

先把根、右、左顺序的遍历结果存入列表，倒序后就是左、右、根。每个节点弹出孩子能向上延伸的非负贡献，用两边之和更新最大路径，再把单边较大贡献传给父节点。

每条简单路径都有一个最高点，最高点两侧可以独立决定是否延伸到左右子树。后序访问确保所有需要的子树结果已在栈顶。

时间为 O(n)，辅助空间为 O(n)。全负树仍需选择一个节点，故最大值从根的值开始。保存整棵树的遍历顺序避免了按节点查表。

### Python 3 · 对照解

```python
class Solution:
    def maxPathSum(self, root):
        order = []
        todo = [root]
        while todo:
            node = todo.pop()
            order.append(node)
            if node.left:
                todo.append(node.left)
            if node.right:
                todo.append(node.right)
        best = root.val
        gains = []
        for node in reversed(order):
            right = gains.pop() if node.right else 0
            left = gains.pop() if node.left else 0
            through = node.val + left + right
            if through > best:
                best = through
            one = node.val + (left if left > right else right)
            gains.append(one if one > 0 else 0)
        return best
```

## C++ 与 Java 的实现细节

某节点处可以同时接两侧非负贡献更新全局答案，向父节点返回时只能保留较大的一支。全负树仍必须选一个节点。时间 O(n)，递归空间 O(h)。

### C++

```cpp
class Solution {
    int gain(TreeNode* p, int& best) {
        if (!p) return 0;
        int a = max(0, gain(p->left, best)), b = max(0, gain(p->right, best));
        best = max(best, p->val + a + b);
        return p->val + max(a, b);
    }

public:
    int maxPathSum(TreeNode* root) {
        int best = INT_MIN;
        gain(root, best);
        return best;
    }
};
```

### Java

```java
class Solution {
    private int gain(TreeNode p, int[] best) {
        if (p == null)
            return 0;
        int a = Math.max(0, gain(p.left, best)), b = Math.max(0, gain(p.right, best));
        best[0] = Math.max(best[0], p.val + a + b);
        return p.val + Math.max(a, b);
    }
    public int maxPathSum(TreeNode root) {
        int[] best = {Integer.MIN_VALUE};
        gain(root, best);
        return best[0];
    }
}
```

## 本地复核

基础解 通过 2 + 45 组、对照解 通过 2 + 46 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
