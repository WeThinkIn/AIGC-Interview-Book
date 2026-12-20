# 111. 二叉树的最小深度

[力扣中国站原题](https://leetcode.cn/problems/minimum-depth-of-binary-tree/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0101-0200.md)

[本题判题记录](https://leetcode.cn/problems/minimum-depth-of-binary-tree/submissions/764036833/)已核对 53/53 个用例。运行时间 1 ms，击败 **84.94%**，内存 43.3 MB，击败 97.97%。 [查看同语言对比](../../官方判题.md)

返回从根节点到最近叶节点的节点数。

## 在层序遍历中遇叶即停

让所有同深度的节点共用一个深度值。检查到首个没有孩子的节点就返回该值。

## 为什么成立

层序遍历按深度递增，若更浅处存在叶节点，搜索早已终止。

## Python 3 实现

```python
class Solution:
    def minDepth(self, root):
        if not root:
            return 0
        level, depth = [root], 1
        while level:
            following = []
            for node in level:
                if node.left is None and node.right is None:
                    return depth
                if node.left:
                    following.append(node.left)
                if node.right:
                    following.append(node.right)
            level = following
            depth += 1
```

时间为 O(n)，辅助空间为 O(w)，w 为最大层宽。

## 边界与验证

只有一个孩子的节点仍须向下走。空树的深度为零。

本地通过 2 组公开输入和 101 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
