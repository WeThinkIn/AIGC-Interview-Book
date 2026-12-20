# 1261. 在受污染的二叉树中查找元素

[力扣中国站原题](https://leetcode.cn/problems/find-elements-in-a-contaminated-binary-tree/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

二叉树所有节点都被改成负一，按根为零、左右孩子分别为 2x+1 和 2x+2 的规则恢复并支持成员查询。

## 在恢复节点值时同步建立查询集合

从根和零组成的状态出发，每次把正确值写回节点并登记到集合，再按规则计算孩子值。查询时直接检查集合。

## 为什么成立

每个节点都只有一条来自根的路径，路径按左右方向唯一决定编号。恢复遍历恰好登记所有存在的节点，因此集合成员判断就是所需结果。

## Python 3 实现

```python
class FindElements:
    def __init__(self, root):
        self.values = set()
        stack = [(root, 0)]
        while stack:
            node, x = stack.pop()
            node.val = x
            self.values.add(x)
            if node.left:
                stack.append((node.left, 2 * x + 1))
            if node.right:
                stack.append((node.right, 2 * x + 2))

    def find(self, target):
        return target in self.values
```

时间为 构造 O(n)，查询期望 O(1)，辅助空间为 O(n)。

## 边界与验证

根的值为零。若查询少且内存有限，也能按 target+1 的二进制低位路径从根查找，不必维护集合。

本地通过 3 组公开输入和 42 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 设计

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
