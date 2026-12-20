# 2476. 二叉搜索树最近节点查询

[力扣中国站原题](https://leetcode.cn/problems/closest-nodes-queries-in-a-binary-search-tree/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

对二叉搜索树的每个查询，找出不大于查询值的最大节点值与不小于查询值的最小节点值。

## 迭代中序遍历后用一次二分定位两侧值

用显式栈做中序遍历得到有序列表。寻找首个大于等于查询值的位置，若相等则两侧都返回它，否则使用插入点左右两邻居。

## 为什么成立

中序顺序按节点值递增。二分将数组分为严格小于目标与不小于目标两段，没有相等元素时两段交界处就是最靠近的上下界。

## Python 3 实现

```python
from bisect import bisect_left


class Solution:
    def closestNodes(self, root, queries):
        values = []
        stack = []
        while root or stack:
            while root:
                stack.append(root)
                root = root.left
            root = stack.pop()
            values.append(root.val)
            root = root.right
        ans = []
        for x in queries:
            i = bisect_left(values, x)
            if i < len(values) and values[i] == x:
                ans.append([x, x])
            else:
                ans.append(
                    [values[i - 1] if i else -1, values[i] if i < len(values) else -1]
                )
        return ans
```

时间为 O(n + q log n)，辅助空间为 O(n)。

## 边界与验证

任意一侧不存在就只给该侧填负一。显式栈避免退化树造成递归深度过大。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 二叉搜索树 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
