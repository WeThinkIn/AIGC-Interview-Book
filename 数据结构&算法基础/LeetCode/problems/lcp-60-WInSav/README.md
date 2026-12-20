# LCP 60. 力扣泡泡龙

[力扣中国站原题](https://leetcode.cn/problems/WInSav/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

最多删掉一个孩子数不超过一的节点，让它的子树整体上移一层，求可能出现的最大层和。

## 合并各深度的上移增量，只检查发生过变化的层

先记录各层原有分数和节点数。每个节点给本层贡献的上移增量等于孩子分数之和减去自身分数。自底向上合并子树的分层增量，复用更长的列表，从浅层开始合并较短列表。遇到可删除节点，只检查上次以来改变的连续几层。

## 为什么成立

删除某节点后，每层只需加上该子树对应深度的增量总和。未改变的层已在更低的可删除节点处检查过。两棵子树合并时新增工作量等于较矮子树的高度，这些高度在全树求和等于节点数减去树高。每次检查都能归因于一次新建或合并，所以总量为线性。

## Python 3 实现

```python
class Solution:
    def getMaxLayerSum(self, root):
        order = [(root, 0)]
        sums, counts = [], []
        for node, d in order:
            if d == len(sums):
                sums.append(0)
                counts.append(0)
            sums[d] += node.val
            counts[d] += 1
            if node.left:
                order.append((node.left, d + 1))
            if node.right:
                order.append((node.right, d + 1))
        best = max(sums)
        partial = {}
        for node, d in reversed(order):
            children = [v for v in (node.left, node.right) if v]
            if children:
                levels, dirty = partial.pop(children[0])
            else:
                levels, dirty = [], 0
            if len(children) == 2:
                small, k = partial.pop(children[1])
                if len(levels) < len(small):
                    levels, small, dirty = small, levels, k
                for j in range(1, len(small) + 1):
                    levels[-j][0] += small[-j][0]
                    levels[-j][1] += small[-j][1]
                dirty = max(dirty, len(small))
            levels.append([sum(v.val for v in children) - node.val, len(children) - 1])
            dirty += 1
            if len(children) < 2:
                for j in range(dirty):
                    gain, delta = levels[-1 - j]
                    if counts[d + j] + delta > 0:
                        best = max(best, sums[d + j] + gain)
                dirty = 0
            partial[node] = levels, dirty
        return best
```

时间为 O(n) 摊还，辅助空间为 O(n)。

## 边界与验证

删除最后一层的唯一节点会让整层消失，不能将该层当成零分。全树都为负数时，保留原树可能更好。

本地通过 3 组公开输入和 120 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 动态规划 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
