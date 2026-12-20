# 113. 路径总和 II

[力扣中国站原题](https://leetcode.cn/problems/path-sum-ii/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0101-0200.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/path-sum-ii/submissions/764144974/)已核对 115/115 个用例。运行时间 1 ms，击败 **52.57%**，内存 19.8 MB，击败 92.73%。 [查看同语言对比](../../官方判题.md)

找出所有从根到叶且节点值总和等于目标值的路径。

## 用退出标记复用一条从根到当前点的路径

用显式栈记录待访问节点和剩余目标。进入节点时追加路径，并在孩子之前压入一个退出标记。处理标记时弹出路径尾部，仅在叶子恰好达标时复制当前路径。

## 为什么成立

深度优先遍历中，节点的退出标记必定在其全部孩子访问后出现。因此路径列表始终和正在访问的祖先链一致，每个叶子恰好检查一次。L 为所有输出路径的总长度。

## Python 3 实现

```python
class Solution:
    def pathSum(self, root, target):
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

## 对照实现 · 用待访问节点的深度恢复公共路径

显式栈保存节点、剩余目标和深度。访问下一节点前按深度截断上一条路径，保留共同的祖先。

按先左后右的深度优先顺序，出栈的新节点的祖先恰好是当前路径中长度等于它深度的前缀。残余目标为零且当前是叶子才记录完整路径。

时间为 O(n+L)，L 为输出元素总数，辅助空间为 O(h)，不含输出。每个入栈的路径元素只会被删去一次。输出要复制路径，避免后面的截断改动既有答案。

```python
class Solution:
    def pathSum(self, root, targetSum):
        if not root:
            return []
        out = []
        path = []
        stack = [(root, targetSum, 0)]
        while stack:
            node, left, depth = stack.pop()
            del path[depth:]
            path.append(node.val)
            remaining = left - node.val
            if not node.left and not node.right:
                if not remaining:
                    out.append(path.copy())
            else:
                if node.right:
                    stack.append((node.right, remaining, depth + 1))
                if node.left:
                    stack.append((node.left, remaining, depth + 1))
        return out
```

## 边界与验证

节点值可能为负，剩余目标变为负数时不能剪枝。达到和要求但仍有孩子的节点也不能结束路径。

本地通过 3 组公开输入和 70 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 回溯 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
