# 119. 杨辉三角 II

[力扣中国站原题](https://leetcode.cn/problems/pascals-triangle-ii/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0101-0200.md)

[本题判题记录](https://leetcode.cn/problems/pascals-triangle-ii/submissions/764037233/)已核对 34/34 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 45.56%。 [查看同语言对比](../../官方判题.md)

返回从零开始编号的第 k 行杨辉三角。

## 递推相邻组合数

第 i 项是组合数 C(k,i)。用前一项乘以 k−i+1，再除以 i 就得到当前值。

## 为什么成立

相邻组合数的阶乘展开约去公共项后，比值恰为 (k−i+1)/i。首项为一，逐项递推即可。

## Python 3 实现

```python
class Solution:
    def getRow(self, rowIndex):
        row = [1]
        for i in range(1, rowIndex + 1):
            row.append(row[-1] * (rowIndex - i + 1) // i)
        return row
```

时间为 O(k)，k 为行号，辅助空间为 O(1)，不计返回行。

## 边界与验证

乘法必须先于整除。第零行直接返回单个 1。

本地通过 3 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

数组 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
