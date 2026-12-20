# 606. 根据二叉树创建字符串

[力扣中国站原题](https://leetcode.cn/problems/construct-string-from-binary-tree/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/construct-string-from-binary-tree/submissions/764149363/)已核对 160/160 个用例。运行时间 5 ms，击败 **38.13%**，内存 20.2 MB，击败 48.92%。 [查看同语言对比](../../官方判题.md)

把二叉树写成尽量少用空括号且仍可还原的先序字符串。

## 以退出标记生成带括号的先序序列

每次进入节点输出左括号与数值，给退出时压入一个补右括号的标记。只有缺失左孩子而右孩子存在时，立即写一个空括号。

## 为什么成立

栈先放右孩子再放左孩子，实际访问就是先根后左再右。单独缺右孩子不会引起歧义，单独缺左孩子则必须占位，故留下的空括号全都有必要。

## Python 3 实现

```python
class Solution:
    def tree2str(self, root):
        if not root:
            return ""
        out = []
        todo = [root]
        while todo:
            p = todo.pop()
            if p is None:
                out.append(")")
                continue
            out.extend(("(", str(p.val)))
            todo.append(None)
            if p.right:
                todo.append(p.right)
                if p.left is None:
                    out.append("()")
            if p.left:
                todo.append(p.left)
        return "".join(out)[1:-1]
```

时间为 O(n)，辅助空间为 O(n)。

## 边界与验证

根节点最外的一对括号不属于结果。显式栈允许处理上万层单链树。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 字符串 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
