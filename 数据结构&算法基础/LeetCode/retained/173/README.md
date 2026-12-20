# 173. 二叉搜索树迭代器

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/173/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 用生成器把中序遍历停在下一个值

显式栈按中序生成节点值，预读一个结果作为缓存。hasNext 只读缓存，重复检查不会消费元素。整个遍历 O(n)，next 均摊 O(1)，初始化和单次最坏操作 O(h)，辅助空间 O(h)。

该 Python 3 版本已通过 1 组公开样例和 90 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class BSTIterator:
    def __init__(self, root):
        self.values = self._traverse(root)
        self.pending = next(self.values, None)

    def _traverse(self, p):
        stack = []
        while p or stack:
            while p:
                stack.append(p)
                p = p.left
            p = stack.pop()
            yield p.val
            p = p.right

    def next(self):
        old = self.pending
        self.pending = next(self.values, None)
        return old

    def hasNext(self):
        return self.pending is not None
```
