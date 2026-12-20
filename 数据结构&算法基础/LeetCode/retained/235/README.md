# 235. 二叉搜索树的最近公共祖先

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/235/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 不排序目标值，直接判断是否同时在一侧

当前节点值严格小于两个目标时，两者必然都在右子树；严格大于两个目标时则都在左子树。其他情况包含某个目标就是祖先的情形，此时应返回当前节点。设树高为 h，时间 O(h)，辅助空间 O(1)。

该 Python 3 版本已通过 3 组公开样例和 64 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class Solution:
    def lowestCommonAncestor(self, root, p, q):
        a, b = p.val, q.val
        while True:
            x = root.val
            if a < x and b < x:
                root = root.left
            elif a > x and b > x:
                root = root.right
            else:
                return root
```
