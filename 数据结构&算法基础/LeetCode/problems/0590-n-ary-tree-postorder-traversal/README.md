# 590. N 叉树的后序遍历

[力扣中国站原题](https://leetcode.cn/problems/n-ary-tree-postorder-traversal/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0501-0600.md)

[本题判题记录](https://leetcode.cn/problems/n-ary-tree-postorder-traversal/submissions/764148760/)已核对 38/38 个用例。运行时间 58 ms，击败 **73.05%**，内存 20.5 MB，击败 99.03%。 [查看同语言对比](../../官方判题.md)

按先遍历全部孩子、最后访问父节点的顺序输出 N 叉树。

## 将先根且从右向左的遍历整体翻转

弹出一个节点后记录其值，按从左到右的顺序将孩子压栈。这样先访问根，再由右至左处理各棵子树，最后反转整个数组。

## 为什么成立

反转后根移动到末尾，子树之间恢复从左向右的次序。每棵子树自己的遍历序列也同时反转，递归满足后序要求。

## Python 3 实现

```python
class Solution:
    def postorder(self, root):
        if not root:
            return []
        stack = [root]
        ans = []
        while stack:
            node = stack.pop()
            ans.append(node.val)
            stack.extend(node.children)
        ans.reverse()
        return ans
```

时间为 O(n)，辅助空间为 O(n) 最坏情况。

## 边界与验证

这次无需反转孩子数组。最终反转使用原地 reverse，避免另外复制整个输出数组。

本地通过 2 组公开输入和 47 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

栈 · 树 · 深度优先搜索

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
