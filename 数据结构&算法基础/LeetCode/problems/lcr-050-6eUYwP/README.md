# LCR 050. 路径总和 III

[力扣中国站原题](https://leetcode.cn/problems/6eUYwP/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

统计树中向下延伸、节点值之和等于目标的路径条数，起点和终点都可以在树内部。

## 只统计当前根路径上的前缀和

沿根到当前节点维护前缀和 S。进入节点时，查找前缀 S−target 在当前祖先路径上的出现次数，再登记 S。退出节点时撤销这次登记。

## 为什么成立

每个满足条件的祖先前缀都唯一确定一个以当前节点结尾的区间。退出时减回计数，保证其他分支的前缀不会被误用。删除归零键后，字典只保留当前路径的信息。

## Python 3 实现

```python
class Solution:
    def pathSum(self, root, targetSum):
        prefixes = {0: 1}
        result = 0
        stack = [(root, 0, False)] if root else []
        while stack:
            node, total, leave = stack.pop()
            if leave:
                prefixes[total] -= 1
                if prefixes[total] == 0:
                    del prefixes[total]
                continue
            total += node.val
            result += prefixes.get(total - targetSum, 0)
            prefixes[total] = prefixes.get(total, 0) + 1
            stack.append((node, total, True))
            if node.right:
                stack.append((node.right, total, False))
            if node.left:
                stack.append((node.left, total, False))
        return result
```

时间为 期望 O(n)，辅助空间为 O(h)。

## 边界与验证

初始前缀和零必须计一次，才能覆盖从根出发的路径。全零链上长度为 n 时应有 n(n+1)/2 条目标为零的路径。

本地通过 2 组公开输入和 45 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
