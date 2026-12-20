# 1110. 删点成林

[力扣中国站原题](https://leetcode.cn/problems/delete-nodes-and-return-forest/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1101-1200.md)

从二叉树中删除给定值的全部节点，返回剩余森林中的各棵树根。

## 以父节点是否删除判断新树的根

栈中记录当前节点及其父节点是否被删。若当前节点保留且父节点已删，就把它作为新根。将孩子入栈后，断掉所有指向待删孩子的边。

## 为什么成立

保留节点是新树根的充要条件是原有的父边不再存在。所有保留节点之间原本存在的边都继续保留，因此分量及其根节点恰好对应要求的森林。h 为树高，d 为删除列表长度。

## Python 3 实现

```python
class Solution:
    def delNodes(self, root, to_delete):
        removed = set(to_delete)
        out = []
        if not root:
            return out
        stack = [(root, True)]
        while stack:
            node, is_root = stack.pop()
            gone = node.val in removed
            if is_root and not gone:
                out.append(node)
            if node.left:
                stack.append((node.left, gone))
                if node.left.val in removed:
                    node.left = None
            if node.right:
                stack.append((node.right, gone))
                if node.right.val in removed:
                    node.right = None
        return out
```

时间为 O(n+d)，辅助空间为 O(h+d)。

## 边界与验证

原根按父节点已删除处理。连续删除多层时仍需访问全部后代，所以要在断边之前保存子节点。

本地通过 2 组公开输入和 42 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 数组 · 哈希表

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
