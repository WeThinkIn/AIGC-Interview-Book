# 1780. 判断一个数字是否可以表示成三的幂的和

[力扣中国站原题](https://leetcode.cn/problems/check-if-number-is-a-sum-of-powers-of-three/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

判断一个正整数能否表示为若干不同的三的非负整数次幂之和。

## 检查三进制表示是否含二

连续除以三并检查余数，任何一位为二就立即返回假。

## 为什么成立

三进制展开唯一，每个幂最多使用一次恰好要求对应系数只能是零或一。反之可将所有为一的位对应的幂相加。

## Python 3 实现

```python
class Solution:
    def checkPowersOfThree(self, n):
        while n:
            n, r = divmod(n, 3)
            if r == 2:
                return False
        return True
```

时间为 O(log n)，辅助空间为 O(1)。

## 边界与验证

三的零次幂为一，也允许选取。

本地通过 3 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数学

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
