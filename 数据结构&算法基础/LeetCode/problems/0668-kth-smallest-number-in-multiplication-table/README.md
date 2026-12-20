# 668. 乘法表中第k小的数

[力扣中国站原题](https://leetcode.cn/problems/kth-smallest-number-in-multiplication-table/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/kth-smallest-number-in-multiplication-table/submissions/764152074/)已核对 71/71 个用例。运行时间 136 ms，击败 **99.37%**，内存 19 MB，击败 78.48%。 [查看同语言对比](../../官方判题.md)

找 m 行 n 列乘法表按非递减顺序的第 k 个数。

## 二分数值并按行统计不大于它的格数

对候选 x，先合并整行都不超过 x 的部分，剩余第 i 行贡献 x 整除 i 个元素。二分首个总数达到 k 的 x。

## 为什么成立

计数随 x 单调不减，第一次达到 k 的值就是目标。按行主序从一开始编号，第 i 行第 j 列的积 ij 不超过位置编号 (i−1)n+j，因此前 k 格都不超过 k，可将上界设为 k。

## Python 3 实现

```python
class Solution:
    def findKthNumber(self, m, n, k):
        if m > n:
            m, n = n, m
        lo, hi = 1, k
        while lo < hi:
            x = (lo + hi) // 2
            full = min(m, x // n)
            count = full * n + sum(x // i for i in range(full + 1, min(m, x) + 1))
            if count >= k:
                hi = x
            else:
                lo = x + 1
        return lo
```

时间为 O(min(m,n) log(k+1))，辅助空间为 O(1)。

## 边界与验证

相同数值出现多次要分别计入。交换行列以便只遍历较小的维度。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数学 · 二分查找

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
