# 102. 二叉树的层序遍历

[力扣中国站原题](https://leetcode.cn/problems/binary-tree-level-order-traversal/) · 中等 · 二叉树 · [主实现](solution.py) · [对照实现](alternative.py) · [同类题](../../Hot100.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比相同，内存击败百分比更高。[本题判题记录](https://leetcode.cn/problems/binary-tree-level-order-traversal/submissions/764026418/)已核对 35/35 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.7 MB，击败 86.01%。 [查看同语言对比](../../官方判题.md)

按深度从小到大输出二叉树节点值，同一层从左到右排列。空树返回空列表。

## 入队新节点前固定本层宽度

用双端队列保存待访问节点。在每一轮开头读取一次队长，本轮只取出这么多个节点，按先左后右的顺序追加它们的孩子。

若第二层是 `[8, 9]`，`8` 只有右孩子 `12`，`9` 只有左孩子 `13`。取出 `8` 后，队列变为 `[9, 12]`。再取出 `9` 本层就结束，`[12, 13]` 留给下一轮。

## 为什么成立

初始队列只有根。假设某轮开始队列包含本层全部节点，且顺序从左到右。先进先出保证孩子排在未处理的父节点后面，逐个父节点先左后右追加孩子，下一轮自然只剩下一层，顺序也正确。

## Python 3 实现

二叉树节点 `TreeNode` 由力扣提供。

```python
from collections import deque


class Solution:
    def levelOrder(self, root):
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

时间复杂度为 `O(n)`，辅助空间为 `O(w)`。

`w` 是最大层宽，队列短暂混合相邻两层，大小至多为两层宽度之和。若把返回结果也计入，空间为 `O(n)`。用列表从头删除会反复搬移元素，宽树上代价明显。

可对照[另一种写法](alternative.py)，用两份列表切换当前层与下一层。 该版本的[官方记录](https://leetcode.cn/problems/binary-tree-level-order-traversal/submissions/764026418/)显示运行时间击败 100.00%，内存击败 86.01%。

## 对照实现 · 当前层与下一层分别存放

对当前层做一次列表推导收集节点值，再按父节点顺序依次展开左、右孩子。每个孩子只进入下一层一次。总时间 O(n)，辅助空间 O(w)，其中 w 为最大层宽。

```python
class Solution:
    def levelOrder(self, root):
        layer = [root] if root else []
        result = []
        while layer:
            result.append([node.val for node in layer])
            layer = [child for node in layer for child in (node.left, node.right)
                     if child is not None]
        return result
```

## 边界与验证

一边出队一边用当前队长判定本层结束会让两层混在一起。测试用深度优先分层作为对照，还覆盖 2,000 个节点的单链树。

主实现已通过本地测试。力扣中国站官方通过。 [提交 764025816](https://leetcode.cn/problems/binary-tree-level-order-traversal/submissions/764025816/) 的运行时间击败 100.00%，内存击败 13.96%。 [查看验证记录](verification.json)

[回到题解目录](../../README.md) · [两种实现的本地对比](../../本地对比.md) · [复习相关原理](../../../04_树堆图高频考点.md#q-003)
