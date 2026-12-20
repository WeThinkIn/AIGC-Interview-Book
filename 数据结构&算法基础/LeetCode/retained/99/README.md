# 99. 恢复二叉搜索树

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/99/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 用显式栈记录逆序对两端

中序序列本应严格递增。第一次下降时，前一个节点是偏大的错误值；最后一次下降时，当前节点是偏小的错误值。两个节点相邻时也适用。只交换这两个值，无需临时改动孩子指针。时间 O(n)，辅助空间 O(h)。

该 Python 3 版本已通过 2 组公开样例和 100 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class Solution:
    def recoverTree(self, root) -> None:
        stack = []
        first = last = prev = None
        p = root
        while p or stack:
            while p:
                stack.append(p)
                p = p.left
            p = stack.pop()
            if prev and prev.val > p.val:
                if first is None:
                    first = prev
                last = p
            prev = p
            p = p.right
        if first:
            first.val, last.val = last.val, first.val
```
