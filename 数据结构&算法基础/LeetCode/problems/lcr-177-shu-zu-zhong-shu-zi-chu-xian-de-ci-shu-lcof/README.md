# LCR 177. 撞色搭配

[力扣中国站原题](https://leetcode.cn/problems/shu-zu-zhong-shu-zi-chu-xian-de-ci-shu-lcof/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

数组中恰有两种颜色各出现一次，其余颜色均成对出现，找出这两个不同的颜色编号。

## 取两种单独颜色异或结果中的最低置位

先把所有颜色异或，取结果中最低的一个一位。只对该位为一的颜色再次异或得到其中一个编号，再利用总异或值求另一个。

## 为什么成立

同一种颜色出现两次会在异或中抵消。两个单次值在选中的位上必然不同，因而只有一个进入第二轮的分组，其余成对值仍然一起抵消。

## Python 3 实现

```python
class Solution:
    def sockCollocation(self, sockets):
        both = 0
        for x in sockets:
            both ^= x
        bit = both & -both
        one = 0
        for x in sockets:
            if x & bit:
                one ^= x
        return [one, both ^ one]
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

分组依据必须取总异或值中为一的位。任取某个固定位置，两个单次值可能仍然分到同一组。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
