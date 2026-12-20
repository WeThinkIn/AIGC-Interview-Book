# 655. 输出二叉树

[力扣中国站原题](https://leetcode.cn/problems/print-binary-tree/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/print-binary-tree/submissions/764151418/)已核对 73/73 个用例。运行时间 1 ms，击败 **11.48%**，内存 19 MB，击败 95.08%。 [查看同语言对比](../../官方判题.md)

将二叉树各节点居中放入规定尺寸的字符串矩阵。

## 按完全二叉树位置计算显示列

层序遍历记录每个节点在同层满二叉树中的位置。确定总高度后，每层按等宽区间分配节点，放在各自区间的中间列。

## 为什么成立

深度 d 时共有 2ᵈ 个位置，每个占宽 2⁽ʰ⁻ᵈ⁾ 的区间。取其中心并换成零起点下标，正好得到根居中、下一层左右各偏移一半的排列。

## Python 3 实现

```python
class Solution:
    def printTree(self, root):
        levels = []
        row = [(root, 0)]
        while row:
            levels.append(row)
            nxt = []
            for node, path in row:
                if node.left:
                    nxt.append((node.left, 2 * path))
                if node.right:
                    nxt.append((node.right, 2 * path + 1))
            row = nxt
        height = len(levels)
        answer = [[""] * ((1 << height) - 1) for _ in levels]
        for depth, row in enumerate(levels):
            for node, path in row:
                column = ((2 * path + 1) << (height - depth - 1)) - 1
                answer[depth][column] = str(node.val)
        return answer
```

时间为 O(h·2ʰ)，h 为层数，辅助空间为 O(n)，不计输出。

## 边界与验证

空位置也占列，不能只按当前层实际节点数来分配间隔。矩阵空位使用空字符串。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
