# 111. 二叉树的最小深度

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/111/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 在单孩子路段直接走到下一个分叉

主动跳过连续单孩子路径，并用当前找到的最浅叶子深度剪去过深的分支。每个节点至多访问一次，最坏时间 O(n)，辅助栈 O(h)。层序遍历能更早确认浅层答案，这一版在非常宽的树上保留的节点更少。

该 Python 3 版本已通过 2 组公开样例和 101 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class Solution:
    def minDepth(self, root):
        if not root:
            return 0
        best = float("inf")
        stack = [(root, 1)]
        while stack:
            p, level = stack.pop()
            while p and level < best:
                a, b = p.left, p.right
                if not a and not b:
                    best = level
                    break
                level += 1
                if a and b:
                    stack.append((b, level))
                p = a or b
        return best
```
