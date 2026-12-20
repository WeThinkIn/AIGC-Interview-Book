# 1361. 验证二叉树

[力扣中国站原题](https://leetcode.cn/problems/validate-binary-tree-nodes/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

判断给出的左右孩子关系能否恰好构成一棵包含所有节点的二叉树。

## 检验唯一父节点和从根可达性

先检查每个孩子最多出现一次，找出唯一没有父节点的根，再从根向下展开并统计访问数量。

## 为什么成立

一个从根可达的环会让入口节点拥有两个父节点，或让根拥有父节点，二者均已排除。因此根的可达部分是一棵树，统计全部 n 个节点还可排除独立的环。

## Python 3 实现

```python
from itertools import chain


class Solution:
    def validateBinaryTreeNodes(self, n, leftChild, rightChild):
        has_parent = bytearray(n)
        for v in chain(leftChild, rightChild):
            if v != -1:
                if has_parent[v]:
                    return False
                has_parent[v] = 1
        if has_parent.count(0) != 1:
            return False
        todo = [has_parent.index(0)]
        for i in todo:
            if leftChild[i] != -1:
                todo.append(leftChild[i])
            if rightChild[i] != -1:
                todo.append(rightChild[i])
        return len(todo) == n
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

同一个孩子同时出现在左右两侧也不合法。空孩子用负一表示，应当跳过。

本地通过 3 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 并查集

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
