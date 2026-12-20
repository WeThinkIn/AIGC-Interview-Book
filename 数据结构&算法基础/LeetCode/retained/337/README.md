# 337. 打家劫舍 III

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/337/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 直接返回不抢根与任意选择的两个收益

每个孩子只返回两项。若当前节点不抢，两个孩子都可自由选择；若抢，两个孩子都必须放弃各自的根。普通树直接递归，深度超过 256 时用显式后序遍历求剩余子树，避免触及 Python 默认递归上限。时间 O(n)，辅助空间 O(h)。

该 Python 3 版本已通过 2 组公开样例和 75 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class Solution:
    def rob(self, root):
        def deep(root):
            todo = [(root, False)]
            values = []
            while todo:
                p, seen = todo.pop()
                if p is None:
                    values.append((0, 0))
                elif seen:
                    c, d = values.pop()
                    a, b = values.pop()
                    values.append((b + d, max(b + d, p.val + a + c)))
                else:
                    todo.extend(((p, True), (p.right, False), (p.left, False)))
            return values[0]

        def visit(p, h):
            if not p:
                return 0, 0
            if h == 256:
                return deep(p)
            a, b = visit(p.left, h + 1)
            c, d = visit(p.right, h + 1)
            skip = b + d
            take = p.val + a + c
            return skip, take if take > skip else skip

        return visit(root, 0)[1]
```
