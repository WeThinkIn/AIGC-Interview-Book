# 1220. 统计元音字母序列的数目

[力扣中国站原题](https://leetcode.cn/problems/count-vowels-permutation/) · 困难 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1201-1300.md)

根据元音字母相邻出现的限制，计算所有长度为 n 的合法字符串数量并取模。

## 对五个结尾状态的转移矩阵快速幂

按最后一个字母属于 a、e、i、o、u 统计五个计数。矩阵每行标记可以转移到该字母的前驱。长度为一时每个计数都是一，乘上转移矩阵的 n−1 次幂即可。

## 为什么成立

添加一个字符只取决于前一个结尾，所以一次矩阵乘法准确表达一次扩展。按指数的二进制位做平方与累乘，矩阵阶数固定为五。

## Python 3 实现

```python
class Solution:
    def countVowelPermutation(self, n):
        mod = 1_000_000_007
        matrix = [
            [0, 1, 1, 0, 1],
            [1, 0, 1, 0, 0],
            [0, 1, 0, 1, 0],
            [0, 0, 1, 0, 0],
            [0, 0, 1, 1, 0],
        ]

        def mul(x, y):
            cols = list(zip(*y))
            return [
                [sum(a * b for a, b in zip(row, col)) % mod for col in cols]
                for row in x
            ]

        v = [[1]] * 5
        n -= 1
        while n:
            if n & 1:
                v = mul(matrix, v)
            n >>= 1
            if n:
                matrix = mul(matrix, matrix)
        return sum(row[0] for row in v) % mod
```

时间为 O(log n)，辅助空间为 O(1)。

## 边界与验证

矩阵的行是新结尾，列是原结尾。n 等于一时不需要转移，应得到五。

本地通过 2 组公开输入和 42 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
