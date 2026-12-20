# 563. 二叉树的坡度

[力扣中国站原题](https://leetcode.cn/problems/binary-tree-tilt/) · 简单 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0501-0600.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/binary-tree-tilt/submissions/764161642/)已核对 77/77 个用例。运行时间 6 ms，击败 **24.86%**，内存 20.2 MB，击败 39.19%。 [查看同语言对比](../../官方判题.md)

统计所有节点左右子树和的绝对差之和。

## 后序计算并及时释放子树和

用栈安排每个节点的进入和退出。退出时读出两个孩子的子树和，累计当前坡度后只保留当前子树的总和。

## 为什么成立

左右孩子在父节点退出前已完成，两个总和恰好覆盖除当前根外的全部后代。每棵子树的和只被父节点取用一次，取用后即可丢弃。

## Python 3 实现

```python
class Solution:
    def findTilt(self, root):
        if not root:
            return 0
        todo = [(root, False)]
        sums = {}
        tilt = 0
        while todo:
            node, seen = todo.pop()
            if seen:
                a = sums.pop(node.left, 0)
                b = sums.pop(node.right, 0)
                tilt += abs(a - b)
                sums[node] = node.val + a + b
            else:
                todo.append((node, True))
                if node.left:
                    todo.append((node.left, False))
                if node.right:
                    todo.append((node.right, False))
        return tilt
```

时间为 O(n) 期望，辅助空间为 O(h)，h 为树高。

## 对照实现 · 按父节点在前的顺序收集，再逆序求子树和

先得到父节点一定排在孩子前面的列表，再从列表末尾依次弹出节点。取两侧已经算好的子树和，累加差的绝对值并保存本节点子树和。

逆序保证每个孩子都已完成。树中每个节点至多有一个父节点，孩子的和一经取出便不会再被使用，所以可同时从表中删除。

时间为 O(n)，辅助空间为 O(n)。缺失子树按零处理。整个过程不改节点值，长链不需要递归。

```python
class Solution:
    def findTilt(self, root):
        if not root:
            return 0
        stack = [root]
        for x in stack:
            if x.left:
                stack.append(x.left)
            if x.right:
                stack.append(x.right)
        sums = {}
        ans = 0
        while stack:
            x = stack.pop()
            a = sums.pop(x.left, 0) if x.left else 0
            b = sums.pop(x.right, 0) if x.right else 0
            ans += abs(a - b)
            sums[x] = a + b + x.val
        return ans
```

## 边界与验证

空子树和为零。当前节点的值只加入传给父节点的总和，不能混入当前坡度。

本地通过 3 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 二叉树 · 树形 DP

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
