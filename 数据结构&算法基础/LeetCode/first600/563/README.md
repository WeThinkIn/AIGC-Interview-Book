# 563. 二叉树的坡度

简单 · 算法 · [原题](https://leetcode.cn/problems/binary-tree-tilt/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../562/README.md) · [下一题](../564/README.md)

统计所有节点左右子树和的绝对差之和。

Python 3 推荐先看[对照解](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/binary-tree-tilt/submissions/764147947/) | 77/77 | 8 ms | 12.16% | 20.3 MB | 19.19% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/binary-tree-tilt/submissions/764161642/) | 77/77 | 6 ms | 24.86% | 20.2 MB | 39.19% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 后序计算并及时释放子树和

用栈安排每个节点的进入和退出。退出时读出两个孩子的子树和，累计当前坡度后只保留当前子树的总和。

### 为什么成立

左右孩子在父节点退出前已完成，两个总和恰好覆盖除当前根外的全部后代。每棵子树的和只被父节点取用一次，取用后即可丢弃。

时间复杂度为 `O(n) 期望`，辅助空间为 `O(h)，h 为树高`。

### 边界条件

空子树和为零。当前节点的值只加入传给父节点的总和，不能混入当前坡度。

### Python 3 · 基础解

```python
class Solution:
    def findTilt(self, root):
        if not root:
            return 0
        todo = [(root, False)]
        sums = {}
        tilt = 0
        while todo:
            node, seen = todo.pop()
            if seen:
                a = sums.pop(node.left, 0)
                b = sums.pop(node.right, 0)
                tilt += abs(a - b)
                sums[node] = node.val + a + b
            else:
                todo.append((node, True))
                if node.left:
                    todo.append((node.left, False))
                if node.right:
                    todo.append((node.right, False))
        return tilt
```

## 按父节点在前的顺序收集，再逆序求子树和

先得到父节点一定排在孩子前面的列表，再从列表末尾依次弹出节点。取两侧已经算好的子树和，累加差的绝对值并保存本节点子树和。

逆序保证每个孩子都已完成。树中每个节点至多有一个父节点，孩子的和一经取出便不会再被使用，所以可同时从表中删除。

时间为 O(n)，辅助空间为 O(n)。缺失子树按零处理。整个过程不改节点值，长链不需要递归。

### Python 3 · 对照解

```python
class Solution:
    def findTilt(self, root):
        if not root:
            return 0
        stack = [root]
        for x in stack:
            if x.left:
                stack.append(x.left)
            if x.right:
                stack.append(x.right)
        sums = {}
        ans = 0
        while stack:
            x = stack.pop()
            a = sums.pop(x.left, 0) if x.left else 0
            b = sums.pop(x.right, 0) if x.right else 0
            ans += abs(a - b)
            sums[x] = a + b + x.val
        return ans
```

## C++ 与 Java 的实现细节

后序遍历返回经过当前节点的整棵子树之和，局部坡度是两个孩子返回值之差的绝对值。两种信息分开保存，时间 O(n)，递归栈 O(h)。

### C++

```cpp
class Solution {
public:
    int findTilt(TreeNode* root) {
        int ans = 0;
        auto sum = [&](auto&& self, TreeNode* p) -> int {
            if (!p) return 0;
            int left = self(self, p->left), right = self(self, p->right);
            ans += abs(left - right);
            return p->val + left + right;
        };
        sum(sum, root);
        return ans;
    }
};
```

### Java

```java
class Solution {
    private int sum(TreeNode p, int[] ans) {
        if (p == null) return 0;
        int left = sum(p.left, ans), right = sum(p.right, ans);
        ans[0] += Math.abs(left - right);
        return p.val + left + right;
    }
    public int findTilt(TreeNode root) {
        int[] ans = new int[1];
        sum(root, ans);
        return ans[0];
    }
}
```

## 本地复核

基础解 通过 3 + 50 组、对照解 通过 3 + 50 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
