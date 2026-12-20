# 427. 建立四叉树

[力扣中国站原题](https://leetcode.cn/problems/construct-quad-tree/) · 中等 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0401-0500.md)

本次实测优先选用[对照实现](alternative.py)。时间击败百分比更高，这一版的内存击败百分比较低。[本题判题记录](https://leetcode.cn/problems/construct-quad-tree/submissions/764160046/)已核对 24/24 个用例。运行时间 100 ms，击败 **45.30%**，内存 20.7 MB，击败 8.72%。 [查看同语言对比](../../官方判题.md)

把边长为二的幂的二值方阵压缩为四叉树，同值区域用一个叶节点表示。

## 自底向上合并颜色相同的四个叶节点

将当前区域按中线分为四个象限，先求出四棵子树。当四个结果都是同值叶节点时直接保留其中一个，否则新建内部节点连接四棵子树。

## 为什么成立

单格区域一定可以直接表示。较大区域全相同当且仅当四个象限都全相同且颜色一致，这恰好是归并条件。总节点数与网格单元数同阶。

## Python 3 实现

```python
class Solution:
    def construct(self, grid):
        def build(i, j, size):
            if size == 1:
                return Node(bool(grid[i][j]), True, None, None, None, None)
            h = size >> 1
            a, b, c, d = (
                build(i, j, h),
                build(i, j + h, h),
                build(i + h, j, h),
                build(i + h, j + h, h),
            )
            if (
                a.isLeaf
                and b.isLeaf
                and c.isLeaf
                and d.isLeaf
                and a.val == b.val == c.val == d.val
            ):
                return a
            return Node(True, False, a, b, c, d)

        return build(0, 0, len(grid))
```

时间为 O(n²)，辅助空间为 O(log n) 递归栈，不计结果树。

## 对照实现 · 二维前缀和识别整片叶节点

预存二维前缀和。每次构造一个正方形时，先用四个角计算其中一的数量。全零或全一直接建叶子，混合区域才递归细分。

二进制区域的和等于零或面积，当且仅当所有格子相同。其余区域必须拆分，四个象限各自递归后恰好覆盖原区域。

时间为 O(n²)，辅助空间为 O(n²)。四个孩子始终按左上、右上、左下、右下排列。大块同色时可避免生成大量临时子节点。

```python
class Solution:
    def construct(self, grid):
        n = len(grid)
        pref = [[0] * (n + 1)]
        for row in grid:
            old = pref[-1]
            vals = [0]
            s = 0
            for j, x in enumerate(row, 1):
                s += x
                vals.append(old[j] + s)
            pref.append(vals)

        def build(i, j, w):
            total = pref[i + w][j + w] - pref[i][j + w] - pref[i + w][j] + pref[i][j]
            if total == 0 or total == w * w:
                return Node(bool(total), True, None, None, None, None)
            h = w // 2
            return Node(
                False,
                False,
                build(i, j, h),
                build(i, j + h, h),
                build(i + h, j, h),
                build(i + h, j + h, h),
            )

        return build(0, 0, n)
```

## 边界与验证

只比较四个根的 val 不够。内部节点的 val 没有实际含义，必须先确认四个根都是叶节点。

本地通过 2 组公开输入和 46 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

树 · 数组 · 分治 · 矩阵

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
