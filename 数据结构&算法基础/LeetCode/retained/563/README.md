# 563. 二叉树的坡度

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/563/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 用返回值传递子树和，深树切换显式栈

普通树由递归直接返回子树的和，省去节点到结果的字典。达到 256 层后改用显式后序栈，避免深链导致递归溢出。左右和的绝对差只在父节点汇总一次。时间 O(n)，辅助空间 O(h)。

该 Python 3 版本已通过 3 组公开样例和 50 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class Solution:
    def findTilt(self, root):
        answer = 0

        def combine(v, a, b):
            s = v + a + b
            nonlocal answer
            answer += abs(a - b)
            return s

        def rest(p):
            stack = [(p, False)]
            values = []
            while stack:
                x, seen = stack.pop()
                if not x:
                    values.append(0)
                elif seen:
                    right = values.pop()
                    values.append(combine(x.val, values.pop(), right))
                else:
                    stack.extend(((x, True), (x.right, False), (x.left, False)))
            return values[0]

        def dfs(p, h):
            if not p:
                return 0
            if h == 256:
                return rest(p)
            a = dfs(p.left, h + 1) if p.left else 0
            b = dfs(p.right, h + 1) if p.right else 0
            return combine(p.val, a, b)

        dfs(root, 0)
        return answer
```
