# LCR 153. 二叉树中和为目标值的路径

[力扣中国站原题](https://leetcode.cn/problems/er-cha-shu-zhong-he-wei-mou-yi-zhi-de-lu-jing-lcof/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

找出所有从根到叶且节点值总和等于目标值的路径。

## 用退出标记复用一条从根到当前点的路径

用显式栈记录待访问节点和剩余目标。进入节点时追加路径，并在孩子之前压入一个退出标记。处理标记时弹出路径尾部，仅在叶子恰好达标时复制当前路径。

## 为什么成立

深度优先遍历中，节点的退出标记必定在其全部孩子访问后出现。因此路径列表始终和正在访问的祖先链一致，每个叶子恰好检查一次。L 为所有输出路径的总长度。

## Python 3 实现

```python
class Solution:
    def pathTarget(self, root, target):
        if not root:
            return []
        result, path = [], []
        todo = [(root, target)]
        while todo:
            node, left = todo.pop()
            if node is None:
                path.pop()
                continue
            path.append(node.val)
            left -= node.val
            todo.append((None, 0))
            if not node.left and not node.right and left == 0:
                result.append(path.copy())
            if node.right:
                todo.append((node.right, left))
            if node.left:
                todo.append((node.left, left))
        return result
```

时间为 O(n+L)，辅助空间为 O(h)。

## 边界与验证

节点值可能为负，剩余目标变为负数时不能剪枝。达到和要求但仍有孩子的节点也不能结束路径。

本地通过 3 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 回溯 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
