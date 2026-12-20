# 508. 出现次数最多的子树元素和

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/508/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 用返回值传递子树和，深树切换显式栈

普通树由递归直接返回子树的和，省去节点到结果的字典。达到 256 层后改用显式后序栈，避免深链导致递归溢出。每个子树和完成时就记一次频数，最后取出全部达到最大频数的和。期望时间 O(n)，频数表和栈合计占用 O(n) 空间。

该 Python 3 版本已通过 2 组公开样例和 50 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class Solution:
    def findFrequentTreeSum(self, root):
        freq = {}

        def combine(v, a, b):
            s = v + a + b
            freq[s] = freq.get(s, 0) + 1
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
        best = max(freq.values(), default=0)
        return [s for s, c in freq.items() if c == best]
```
