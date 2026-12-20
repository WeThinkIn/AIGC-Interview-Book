# 222. 完全二叉树的节点个数

[力扣中国站原题](https://leetcode.cn/problems/count-complete-tree-nodes/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0201-0300.md)

[本题判题记录](https://leetcode.cn/problems/count-complete-tree-nodes/submissions/764042683/)已核对 18/18 个用例。运行时间 0 ms，击败 **100.00%**，内存 23.4 MB，击败 63.40%。 [查看同语言对比](../../官方判题.md)

求完全二叉树的节点总数，避免遍历每个节点。

## 每次排除一棵满二叉树

用最左路径的长度确定高度 h。若右子树有 h−1 层，左子树已满，否则右子树是高 h−2 的满树。一次计入满树和当前根，只向另一边继续。

## 为什么成立

完全二叉树的末层节点从左向右填入。右侧一旦进入末层，左侧必已填满。若右侧没有进入末层，它的此前各层都已填满。

## Python 3 实现

```python
class Solution:
    def countNodes(self, root):
        def height(node):
            h = 0
            while node:
                h += 1
                node = node.left
            return h

        ans = 0
        h = height(root)
        while root:
            if height(root.right) == h - 1:
                ans += 1 << (h - 1)
                root = root.right
            else:
                ans += 1 << (h - 2)
                root = root.left
            h -= 1
        return ans
```

时间为 O(log² n)，辅助空间为 O(1)。

## 边界与验证

高度按节点层数计。单节点时右侧为空，仍会进入第一个分支，恰好计入根。

本地通过 3 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

位运算 · 树 · 二分查找 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
