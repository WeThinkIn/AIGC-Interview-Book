# 2217. 找到指定长度的回文数

[力扣中国站原题](https://leetcode.cn/problems/find-palindrome-with-fixed-length/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/2201-2300.md)

给定十进制位数，对每个排名找出对应的正回文数，不存在时返回负一。

## 按前半部分的排名镜像生成回文数

前半段包括奇数位的中心数字，从最小的合法前半段加上排名减一。把需要镜像的部分反转后拼在末尾。

## 为什么成立

固定长度下，前半部分唯一确定后半部分。前半部分的数值顺序就是整个回文数的顺序，因此无需枚举排名之前的所有数。

## Python 3 实现

```python
class Solution:
    def kthPalindrome(self, queries, intLength):
        base = 10 ** ((intLength - 1) // 2)
        offset = 2 if intLength % 2 else 1
        out = []
        for q in queries:
            first = base + q - 1
            if first >= base * 10:
                out.append(-1)
                continue
            s = str(first)
            out.append(int(s + s[-offset::-1]))
        return out
```

时间为 O(qL)，q 为查询数，L 为位数，辅助空间为 O(L)，不计返回值。

## 边界与验证

奇数长度不能重复中心位。前半段达到下一个十的整数次幂时已经超出当前长度。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
