# 100. 相同的树

[力扣中国站原题](https://leetcode.cn/problems/same-tree/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0001-0100.md)

[本题判题记录](https://leetcode.cn/problems/same-tree/submissions/764036479/)已核对 68/68 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.2 MB，击败 33.12%。 [查看同语言对比](../../官方判题.md)

判断两棵二叉树的形状与对应节点值是否完全相同。

## 将对应位置的节点成对压栈

从根节点对开始。引用相同则该子树相同。若只有一侧为空或节点值不同就返回假，否则把左右孩子分别配对压栈。

## 为什么成立

两棵非空树相同，等价于根值相等且两组对应子树都相同。显式栈反复应用这个条件，检查结束仍未发现差异即可返回真。h 表示树高。

## Python 3 实现

```python
class Solution:
    def isSameTree(self, p, q) -> bool:
        stack = [(p, q)]
        while stack:
            a, b = stack.pop()
            if a is b:
                continue
            if a is None or b is None or a.val != b.val:
                return False
            stack.append((a.left, b.left))
            stack.append((a.right, b.right))
        return True
```

时间为 O(n)，辅助空间为 O(h)。

## 边界与验证

只有中序序列相同不能判定树形相同。一个左孩子和一个右孩子即使值一样，也属于不同结构。

本地通过 3 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 深度优先搜索 · 广度优先搜索 · 二叉树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
