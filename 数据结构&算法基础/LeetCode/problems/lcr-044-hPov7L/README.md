# LCR 044. 在每个树行中找最大值

[力扣中国站原题](https://leetcode.cn/problems/hPov7L/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

在二叉树每一层找出节点值的最大值。

## 按层展开并记录最大值

以列表保存同一层的节点，计算这一层的最大值，再顺次取出其非空孩子形成下一层。

## 为什么成立

从根所在的第零层开始，深度相同的所有节点恰好生成下一层的全部节点。每个节点只在其所在层参与一次最大值比较。

## Python 3 实现

```python
class Solution:
    def largestValues(self, root):
        layer = [root] if root else []
        answer = []
        while layer:
            answer.append(max(node.val for node in layer))
            layer = [
                child for node in layer for child in (node.left, node.right) if child
            ]
        return answer
```

时间为 O(n)，辅助空间为 O(w)。

## 边界与验证

空树返回空列表。层内可能全为负数，不能从零开始比较。w 表示最大层宽。

本地通过 5 组公开输入和 90 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
