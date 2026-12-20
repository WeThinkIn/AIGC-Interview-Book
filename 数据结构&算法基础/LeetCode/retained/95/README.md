# 95. 不同的二叉搜索树 II

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/95/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 枚举合法的先序空位，再按中序填值

从一个待填的根位置开始，选非空节点会新增两个孩子位置，选空指针则消耗一个位置。恰好放完 n 个节点且空位归零时，得到唯一树形。每次重建全新的节点，按中序次序依次赋值，各结果互不共享可变子树。若树形数为 Cₙ，时间 O(n·Cₙ)，除输出外的路径和栈占 O(n)。

该 Python 3 版本已通过 2 组公开样例和 8 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class Solution:
    def generateTrees(self, n: int):
        if n == 0:
            return []
        out = []
        path = []

        def emit():
            bits = iter(path)
            vals = iter(range(1, n + 1))

            def node():
                if not next(bits):
                    return None
                left = node()
                root = TreeNode(next(vals))
                root.left = left
                root.right = node()
                return root

            out.append(node())

        def generate(left, slots):
            if not slots:
                if not left:
                    emit()
                return
            if left:
                path.append(True)
                generate(left - 1, slots + 1)
                path.pop()
            if slots > 1 or not left:
                path.append(False)
                generate(left, slots - 1)
                path.pop()

        generate(n, 1)
        return out
```
