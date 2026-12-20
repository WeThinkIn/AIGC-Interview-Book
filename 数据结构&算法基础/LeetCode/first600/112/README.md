# 112. 路径总和

简单 · 算法 · [原题](https://leetcode.cn/problems/path-sum/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../111/README.md) · [下一题](../113/README.md)

判断是否有一条从根到叶的路径，其节点值之和等于目标。

Python 3 推荐先看[对照解](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [基础解](main.py) | [官网通过](https://leetcode.cn/problems/path-sum/submissions/764036898/) | 118/118 | 1 ms | 40.45% | 19.9 MB | 78.42% |
| [对照解](alternative.py) | [官网通过](https://leetcode.cn/problems/path-sum/submissions/764041540/) | 118/118 | 0 ms | 100.00% | 19.9 MB | 77.10% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 深度优先搜索记录剩余路径和

栈中保存节点和走到它之前尚需凑出的和。扣除自身后，将余额随孩子一起入栈。

### 为什么成立

对任一栈项，目标减去根到其父节点的路径和等于所存余额。因此到达叶子并扣至零恰好满足题意。

时间复杂度为 `O(n)`，辅助空间为 `O(h)，h 为树高`。

### 边界条件

中途余额为零仍须检查是否为叶子。节点可以为负，余额变负不能剪枝。

### Python 3 · 基础解

```python
class Solution:
    def hasPathSum(self, root, targetSum):
        if not root:
            return False
        stack = [(root, targetSum)]
        while stack:
            node, rest = stack.pop()
            rest -= node.val
            if not node.left and not node.right and rest == 0:
                return True
            if node.right:
                stack.append((node.right, rest))
            if node.left:
                stack.append((node.left, rest))
        return False
```

## 沿单支下降，只缓存分叉

用变量保存当前节点及路径累加和。只有左右孩子都存在时才把右分支和此时的总和压栈。

每个分支要么立即进入，要么带着父路径的精确和等待访问。只在叶子处判断，所以遍历完整且不会误判内部节点。

时间为 O(n)，辅助空间为 O(h)，单链时 O(1)。负数会让路径和降低，不能在中途超过目标时停止。

### Python 3 · 对照解

```python
class Solution:
    def hasPathSum(self, root, targetSum):
        if not root:
            return False
        stack = []
        node, total = root, 0
        while True:
            total += node.val
            if node.left:
                if node.right:
                    stack.append((node.right, total))
                node = node.left
            elif node.right:
                node = node.right
            elif total == targetSum:
                return True
            elif stack:
                node, total = stack.pop()
            else:
                return False
```

## C++ 与 Java 的实现细节

逐层扣除当前节点值，只有抵达叶子时才判断剩余目标是否等于叶子值。左支满足即可短路，最坏时间 O(n)，空间 O(h)。

### C++

```cpp
class Solution {
public:
    bool hasPathSum(TreeNode* root, int targetSum) {
        if (root == nullptr) return false;
        if (root->left == nullptr && root->right == nullptr) return root->val == targetSum;
        return hasPathSum(root->left, targetSum - root->val) ||
               hasPathSum(root->right, targetSum - root->val);
    }
};
```

### Java

```java
class Solution {
    public boolean hasPathSum(TreeNode root, int targetSum) {
        if (root == null)
            return false;
        if (root.left == null && root.right == null)
            return root.val == targetSum;
        return hasPathSum(root.left, targetSum - root.val)
            || hasPathSum(root.right, targetSum - root.val);
    }
}
```

## 本地复核

基础解 通过 3 + 100 组、对照解 通过 3 + 100 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
