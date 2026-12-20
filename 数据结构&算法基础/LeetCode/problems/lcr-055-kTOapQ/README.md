# LCR 055. 二叉搜索树迭代器

[力扣中国站原题](https://leetcode.cn/problems/kTOapQ/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

实现按从小到大的顺序读取二叉搜索树节点的迭代器。

## 用栈按需展开左侧路径

初始把根到最左节点的路径压栈。每次取出栈顶后，把它右子树到最左节点的路径压栈。

## 为什么成立

栈顶总是中序遍历中第一个尚未返回的节点。每个节点只进栈和出栈各一次，连续调用的总耗时与访问节点数和树高之和成正比。

## Python 3 实现

```python
class BSTIterator:
    def __init__(self, root):
        self.stack = []
        self.push_left(root)

    def push_left(self, node):
        while node:
            self.stack.append(node)
            node = node.left

    def next(self):
        node = self.stack.pop()
        self.push_left(node.right)
        return node.val

    def hasNext(self):
        return bool(self.stack)
```

时间为 初始化 O(h)，取下一个摊还 O(1)，辅助空间为 O(h)。

## 边界与验证

hasNext 只检查栈是否非空，不能提前弹出元素。单次 next 可能沿一条长链向下走，常数时间指摊还开销。

本地通过 1 组公开输入和 90 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

栈 · 树 · 设计 · 二叉搜索树

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
