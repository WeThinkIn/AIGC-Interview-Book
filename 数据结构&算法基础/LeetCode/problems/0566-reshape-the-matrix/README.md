# 566. 重塑矩阵

[力扣中国站原题](https://leetcode.cn/problems/reshape-the-matrix/) · 简单 · [主实现](solution.py) · [对照实现](alternative.py) · [同组题目](../../catalog/0501-0600.md)

本次实测优先选用[对照实现](alternative.py)。时间和内存两项均不低于另一版，至少一项更高。[本题判题记录](https://leetcode.cn/problems/reshape-the-matrix/submissions/764161766/)已核对 57/57 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.5 MB，击败 98.34%。 [查看同语言对比](../../官方判题.md)

将矩阵按行主序重排成指定形状，无法重排时返回原矩阵。

## 流式读取矩阵并按新列数分段

先检查元素总数，再把原矩阵各行接成一个迭代器，每次从中取 c 个元素生成新行。

## 为什么成立

每次建立一行都接着上次的末尾，全部 r 行依次覆盖原矩阵的所有元素，读取顺序没有改变。

## Python 3 实现

```python
from itertools import chain, islice


class Solution:
    def matrixReshape(self, mat, r, c):
        if len(mat) * len(mat[0]) != r * c:
            return mat
        it = chain.from_iterable(mat)
        return [list(islice(it, c)) for _ in range(r)]
```

时间为 O(mn)，辅助空间为 O(1)，不计输出。

## 对照实现 · 先按行展开，再按固定列宽切片

先将原矩阵按行连接到一维列表，再每隔目标列数切出一行。

展开与切分都保持原有线性顺序，元素总量相等时恰得到目标行数。

时间为 O(mn)，辅助空间为 O(mn)，不计结果。总元素数不等时直接返回原矩阵。额外的一维列表可以换取批量切片的便利。

```python
from itertools import chain


class Solution:
    def matrixReshape(self, mat, r, c):
        if len(mat) * len(mat[0]) != r * c:
            return mat
        flat = list(chain.from_iterable(mat))
        return [flat[i : i + c] for i in range(0, len(flat), c)]
```

## 边界与验证

总元素数不等时直接返回。无需把所有元素先复制成一维数组。

本地通过 2 组公开输入和 50 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 矩阵 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
