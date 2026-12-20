# 98. 验证二叉搜索树

[中国站原题](https://leetcode.cn/problems/validate-binary-search-tree/) · 二叉树 · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [题单](../../README.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/validate-binary-search-tree/submissions/764032308/)已核对 87/87 个用例。运行时间 0 ms，击败 **100.00%**，内存 20.8 MB，击败 34.85%。 [查看同语言对比](../../官方判题.md)

判断二叉树是否满足严格的二叉搜索树性质，重复值不合法。

## 检查中序遍历是否严格递增

使用显式栈沿左侧下降。每次弹出节点时检查它是否严格大于前一次访问的值，完成后转向右子树。

## 为什么成立

对于任一节点，整棵左子树在它之前被访问，整棵右子树在它之后被访问。全序列严格递增等价于每棵子树都满足全局大小关系。

## Python 3

```python
class Solution:
    def isValidBST(self, root):
        stack = []
        prev = None
        while stack or root:
            while root:
                stack.append(root)
                root = root.left
            root = stack.pop()
            if prev is not None and root.val <= prev:
                return False
            prev = root.val
            root = root.right
        return True
```

时间为 O(n)，辅助空间为 O(h)。

## 对照实现 · 在栈中携带祖先给出的开区间

每个节点带有由祖先约束得到的开区间。访问左孩子时替换上界，访问右孩子时替换下界，某个值落在区间外即可返回。

当前节点通过检查后，其值会收紧对应一侧的原有边界。沿任一路径传递的两个边界已经覆盖全部祖先限制。

时间为 O(n)，辅助空间为 O(h)。边界必须严格排除相等值。h 为树高，显式栈可处理单边长链。

```python
class Solution:
    def isValidBST(self, root):
        stack = [(root, None, None)]
        while stack:
            node, lo, hi = stack.pop()
            x = node.val
            if (lo is not None and x <= lo) or (hi is not None and x >= hi):
                return False
            if node.right:
                stack.append((node.right, x, hi))
            if node.left:
                stack.append((node.left, lo, x))
        return True
```

## 边界与验证

只把节点与父亲比较会漏掉越过祖先边界的值。使用 None 标记尚无前驱，避免最小整数与哨兵相撞。

本地已核对 2 组公开输入和 45 组补充用例。已核对力扣中国站的判题结果。 [核对记录](verification.json)

[上一题 · 将有序数组转换为二叉搜索树](../0108-convert-sorted-array-to-binary-search-tree/README.md) · [下一题 · 二叉搜索树中第 K 小的元素](../0230-kth-smallest-element-in-a-bst/README.md)
