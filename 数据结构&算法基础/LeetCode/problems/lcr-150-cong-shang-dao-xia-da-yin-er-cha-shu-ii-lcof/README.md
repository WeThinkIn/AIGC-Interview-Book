# LCR 150. 彩灯装饰记录 II

[力扣中国站原题](https://leetcode.cn/problems/cong-shang-dao-xia-da-yin-er-cha-shu-ii-lcof/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

按深度从小到大输出二叉树节点值，同一层从左到右排列。空树返回空列表。

## 入队新节点前固定本层宽度

用双端队列保存待访问节点。在每一轮开头读取一次队长，本轮只取出这么多个节点，按先左后右的顺序追加它们的孩子。

若第二层是 [8, 9]，8 只有右孩子 12，9 只有左孩子 13。取出 8 后，队列变为 [9, 12]。再取出 9 本层就结束，[12, 13] 留给下一轮。

## 为什么成立

初始队列只有根。假设某轮开始队列包含本层全部节点，且顺序从左到右。先进先出保证孩子排在未处理的父节点后面，逐个父节点先左后右追加孩子，下一轮自然只剩下一层，顺序也正确。

## Python 3 实现

```python
from collections import deque


class Solution:
    def decorateRecord(self, root):
        if root is None:
            return []
        result = []
        queue = deque([root])
        while queue:
            row = []
            for _ in range(len(queue)):
                node = queue.popleft()
                row.append(node.val)
                if node.left is not None:
                    queue.append(node.left)
                if node.right is not None:
                    queue.append(node.right)
            result.append(row)
        return result
```

时间为 O(n)，辅助空间为 O(w)。

## 边界与验证

一边出队一边用当前队长判定本层结束会让两层混在一起。测试用深度优先分层作为对照，还覆盖 2,000 个节点的单链树。

本地通过 1 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 广度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
