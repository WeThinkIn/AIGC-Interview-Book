# 2415. 反转二叉树的奇数层

[力扣中国站原题](https://leetcode.cn/problems/reverse-odd-levels-of-binary-tree/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2401-2500.md)

给定完美二叉树，反转每个奇数层上节点值的顺序，保持树结构不变。

## 同步遍历成镜像的节点并交换奇数层数值

从根节点的两个孩子开始按镜像配对，左边节点的左孩子与右边节点的右孩子配对，另两个孩子也配对。每向下一层翻转奇偶标记。

## 为什么成立

镜像配对在每一层恰好把从左数第 i 个节点和从右数第 i 个节点对应起来。奇数层对所有这样的节点交换值就完成反转，偶数层只传递配对关系。

## Python 3 实现

```python
class Solution:
    def reverseOddLevels(self, root):
        if not root.left:
            return root
        pairs = [(root.left, root.right, True)]
        while pairs:
            a, b, odd = pairs.pop()
            if odd:
                a.val, b.val = b.val, a.val
            if a.left:
                pairs.append((a.left, b.right, not odd))
                pairs.append((a.right, b.left, not odd))
        return root
```

时间为 O(n)，辅助空间为 O(h)，h 为树高。

## 边界与验证

只有根节点时无需处理。题面保证完美二叉树，对称节点的孩子会同时存在或同时缺失。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
