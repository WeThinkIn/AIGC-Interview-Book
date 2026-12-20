# 103. 二叉树的锯齿形层序遍历

[力扣中国站原题](https://leetcode.cn/problems/binary-tree-zigzag-level-order-traversal/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0101-0200.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/binary-tree-zigzag-level-order-traversal/submissions/764041417/)已核对 33/33 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 87.15%。 [查看同语言对比](../../官方判题.md)

按层返回节点值，相邻两层的读取方向相反。

## 逐层收集，隔层翻转

维护从左到右的当前层。奇数深度翻转本层的值，再按原有节点顺序收集孩子。

## 为什么成立

每个父节点都先放左孩子，再放右孩子。父节点本身始终从左到右，因此下一层仍保持自然次序。

## Python 3 实现

```python
class Solution:
    def zigzagLevelOrder(self, root):
        if not root:
            return []
        level, ans = [root], []
        while level:
            row = [node.val for node in level]
            if len(ans) & 1:
                row.reverse()
            ans.append(row)
            level = [
                child for node in level for child in (node.left, node.right) if child
            ]
        return ans
```

时间为 O(n)，辅助空间为 O(w)，w 为最大层宽。

## 对照实现 · 同步收集当前层与下一层

在同一轮循环写入节点值和下一层节点，收集孩子时始终先左后右，只在奇数层翻转本层输出。

父节点按从左到右的顺序访问，各自的左右孩子保持相同次序，下一层因此仍然有序。翻转值列表不会改变遍历次序。

时间为 O(n)，辅助空间为 O(w)，w 为最大层宽。空树没有任何层。根在第零层，不用翻转。

```python
class Solution:
    def zigzagLevelOrder(self, root):
        if not root:
            return []
        level, result = [root], []
        while level:
            row, following = [], []
            for node in level:
                row.append(node.val)
                if node.left:
                    following.append(node.left)
                if node.right:
                    following.append(node.right)
            if len(result) & 1:
                row.reverse()
            result.append(row)
            level = following
        return result
```

## 边界与验证

只翻转答案中的值。若把节点顺序也颠倒，下一层的子树顺序会错。

本地通过 3 组公开输入和 101 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 广度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
