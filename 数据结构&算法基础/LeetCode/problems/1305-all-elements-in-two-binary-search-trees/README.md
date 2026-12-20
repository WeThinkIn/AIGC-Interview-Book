# 1305. 两棵二叉搜索树中的所有元素

[力扣中国站原题](https://leetcode.cn/problems/all-elements-in-two-binary-search-trees/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1301-1400.md)

将两棵搜索树中的全部元素按非降序放入同一个数组。

## 合并两个惰性中序序列

各用一个栈生成中序序列，再按两路归并的方式依次取更小的项。

## 为什么成立

中序保证每一路都已排序，任何时刻较小的队首一定是所有剩余元素的最小值。每个节点只访问一次。

## Python 3 实现

```python
from heapq import merge


class Solution:
    def getAllElements(self, root1, root2):
        def inorder(node):
            stack = []
            while node or stack:
                while node:
                    stack.append(node)
                    node = node.left
                node = stack.pop()
                yield node.val
                node = node.right

        return list(merge(inorder(root1), inorder(root2)))
```

时间为 O(m+n)，辅助空间为 O(h₁+h₂)，不含结果。

## 边界与验证

一棵树为空时直接读另一棵。相同键要保留全部出现次数。

本地通过 2 组公开输入和 84 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 二叉搜索树 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
