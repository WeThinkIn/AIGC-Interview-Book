# 257. 二叉树的所有路径

[力扣中国站原题](https://leetcode.cn/problems/binary-tree-paths/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0201-0300.md)

[本题判题记录](https://leetcode.cn/problems/binary-tree-paths/submissions/764043181/)已核对 209/209 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.3 MB，击败 34.65%。 [查看同语言对比](../../官方判题.md)

返回从根节点到每个叶节点的完整路径，节点值之间用箭头连接。

## 回溯共享根到当前节点的路径

访问节点时把值加入路径，遇到叶子才把各段拼成字符串。离开节点前弹出自身，供兄弟子树复用已有前缀。

## 为什么成立

进入任一节点前，路径里恰好保存它的所有祖先。加入该节点后若它是叶子，当前路径就是一个完整答案，每个叶子只访问一次。

## Python 3 实现

```python
class Solution:
    def binaryTreePaths(self, root):
        result, path = [], []

        def visit(node):
            if node is None:
                return
            path.append(str(node.val))
            if not node.left and not node.right:
                result.append("->".join(path))
            else:
                visit(node.left)
                visit(node.right)
            path.pop()

        visit(root)
        return result
```

时间为 O(n+L)，L 为所有输出字符串的总长度，辅助空间为 O(h)，h 为树高。

## 边界与验证

只有一个孩子的节点仍要继续走。回溯后应恢复路径，避免相邻分支相互污染。

本地通过 2 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 字符串 · 回溯

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
