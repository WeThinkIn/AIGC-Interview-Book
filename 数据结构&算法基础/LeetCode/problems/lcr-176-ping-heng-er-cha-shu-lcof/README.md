# LCR 176. 判断是否为平衡二叉树

[力扣中国站原题](https://leetcode.cn/problems/ping-heng-er-cha-shu-lcof/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

判断每棵子树左右高度之差是否都不超过一。

## 后序遍历逐个检查左右高度差

显式后序栈先求出子树高度。父节点在两个孩子都处理完后取出高度，一旦差值超出一就立即结束。

## 为什么成立

节点平衡当且仅当左右子树都平衡且两边高度差不超过一。后序次序保证检查父节点时两个子树都已经通过。

## Python 3 实现

```python
class Solution:
    def isBalanced(self, root):
        if not root:
            return True
        stack = [(root, False)]
        heights = {}
        while stack:
            node, done = stack.pop()
            if done:
                a = heights.pop(node.left, 0)
                b = heights.pop(node.right, 0)
                if abs(a - b) > 1:
                    return False
                heights[node] = 1 + max(a, b)
            else:
                stack.append((node, True))
                if node.right:
                    stack.append((node.right, False))
                if node.left:
                    stack.append((node.left, False))
        return True
```

时间为 O(n)，辅助空间为 O(h)。

## 边界与验证

父节点使用完孩子的高度即可丢弃，保存中的高度只对应当前路径沿途待合并的子树。h 表示树高。

本地通过 2 组公开输入和 90 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
