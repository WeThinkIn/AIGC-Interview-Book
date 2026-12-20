# 109. 有序链表转换二叉搜索树

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/109/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 把链表顺序存入数组后按中点建树

扫描链表一次，把值存入连续数组。每次选择区间中点建根，把两端剩余部分分别交给左右子树。中序顺序与输入一致，且两侧规模相差至多一。时间 O(n)，辅助空间 O(n)，适合需要保留随机访问能力的场景。

该 Python 3 版本已通过 2 组公开样例和 101 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class Solution:
    def sortedListToBST(self, head):
        values = []
        while head:
            values.append(head.val)
            head = head.next

        def make(lo, hi):
            if lo >= hi:
                return None
            mid = (lo + hi) // 2
            node = TreeNode(values[mid])
            node.left = make(lo, mid)
            node.right = make(mid + 1, hi)
            return node

        return make(0, len(values))
```
