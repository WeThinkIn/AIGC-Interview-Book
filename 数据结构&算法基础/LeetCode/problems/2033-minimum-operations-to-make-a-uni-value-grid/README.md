# 2033. 获取单值网格的最小操作数

[力扣中国站原题](https://leetcode.cn/problems/minimum-operations-to-make-a-uni-value-grid/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2001-2100.md)

每步可把一个格子的值加或减 x，求使整个网格相等的最少操作次数。

## 检查同余条件后向中位数靠拢

展开排序并取中位数。逐个检查每个数到中位数的距离是否为 x 的整数倍，若是就累加距离除以 x。

## 为什么成立

每步操作不改变模 x 的余数，因此余数不一致时无解。所有值同余时中位数可达，且它最小化绝对距离总和，除以相同步长后操作次数也最少。

## Python 3 实现

```python
class Solution:
    def minOperations(self, grid, x):
        a = sorted(v for row in grid for v in row)
        mid = a[len(a) // 2]
        steps = 0
        for v in a:
            q, r = divmod(abs(v - mid), x)
            if r:
                return -1
            steps += q
        return steps
```

时间为 O(N log N)，N 为总格数，辅助空间为 O(N)。

## 边界与验证

偶数个值可选任意一个中间项。单个格子已经相等，操作数为零。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学 · 矩阵 · 排序

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
